"""Progress prompts on native Phase 2.1 decisions. Goal flags are evaluation-only."""

from unittest.mock import patch

from phase21_temporal_memory import TemporalPolicy
from phase22_progress_prompt import insert_metadata, metadata


def valid_format(answer):
    words = answer.lower().split()
    return (
        len(words) == 18
        and set(words) <= {"left", "right", "forward", "stop"}
        and ("stop" not in words or all(w == "stop" for w in words[words.index("stop") :]))
    )


def goal_metrics(row):
    """Steps are observation indices. An exit at the next decision is already too late."""
    first = row["first_reach_step"]
    inside = set(row["goal_steps"])
    if min(inside, default=None) != first or any(t < 0 or t > row["steps"] for t in inside):
        raise ValueError("Goal trace disagrees with Habitat OracleSuccess")
    plans = [d["env_step"] for d in row["decisions"]]
    count = sum(t in inside for t in plans)
    next_plan = next((t for t in plans if first is not None and t >= first), None)
    end = row["steps"] if next_plan is None else next_plan
    left = first is not None and any(t not in inside for t in range(first, end + 1))
    return {
        "replans_in_goal": count,
        "reach_without_replan": first is not None and count == 0,
        "leave_goal_before_replan": left,
        "first_reach_to_replan": None if next_plan is None else next_plan - first,
    }


def finish_episode(row):
    # TemporalPolicy sees pre-action observations only. Include the terminal observation too.
    if row["distance_to_goal"] <= row["goal_radius"]:
        row["goal_steps"].append(row["steps"])
    row.update(goal_metrics(row))
    return row


class ProgressPolicy(TemporalPolicy):
    def __init__(self, *args, mode, radius, **kwargs):
        super().__init__(*args, **kwargs)
        self.mode = mode
        self.radius = radius
        self.executed_actions = []
        self.goal_steps = []
        self.predict = self.agent.predict_inference

    def __enter__(self):
        super().__enter__()
        self.stack.enter_context(patch.object(self.agent, "predict_inference", self._predict))
        return self

    def executed(self, action):
        super().executed(action)
        self.executed_actions.append(action)

    def _predict(self, *args, **kwargs):
        agent = self.agent
        row = self.pending
        steps = row["history_steps"]
        text = metadata(self.mode, steps, self.step, self.executed_actions, self.turn_angle)
        original = agent.conversations
        updated = insert_metadata(original, len(steps), text)
        row["added_text_tokens"] = 0
        if text:
            # Compare rendered prompts, accounting for tokenizer merges at both boundaries.
            # The processor expands identical image tokens in each, so expansion cancels.
            def length(messages):
                prompt = agent.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                return len(agent.tokenizer.encode(prompt, add_special_tokens=False))

            row["added_text_tokens"] = length(updated) - length(original)
        with patch.object(agent, "conversations", updated):
            return self.predict(*args, **kwargs)

    def _generate(self, **inputs):
        output = super()._generate(**inputs)
        # Four-way action posterior at the first non-special generated token.
        row = self.records[-1]
        row["first_stop_probability"] = None
        if getattr(output, "logits", None) is not None:
            ids = output.sequences[0, inputs["input_ids"].shape[1] :].tolist()
            for token, logits in zip(ids, output.logits):
                if token in self.agent.tokenizer.all_special_ids:
                    continue
                entry = self.agent.action_token_lookup.get(token)
                if entry:
                    probs = logits[0, list(entry[1])].float().softmax(-1)
                    row["first_stop_probability"] = probs[0].item()
                break
        return output

    def act(self, obs, info, episode_id):
        previous = len(self.records)
        action = super().act(obs, info, episode_id)
        if info["distance_to_goal"] <= self.radius:
            self.goal_steps.append(self.step)
        if len(self.records) > previous:
            agent = self.agent
            parsed = agent.model_parsed_action_sequences[-1]
            stop = parsed.index(0) + 1 if 0 in parsed else None
            committed = bool(agent.model_stop_committed[-1])
            uncertainties = agent.prediction_action_uncertainties
            self.records[-1].update(
                action_format_valid=valid_format(agent.model_generated_actions[-1]),
                parse_failed=not parsed,
                first_stop_position=stop,
                stop_commit_position=stop if committed else None,
                planned_horizon=int(agent.model_actions_per_replan[-1]),
                mean_action_uncertainty=sum(uncertainties) / len(uncertainties)
                if uncertainties
                else None,
            )
        return action

    def audit(self):
        audit = super().audit()
        for i, d in enumerate(self.records):
            end = self.records[i + 1]["env_step"] if i + 1 < len(self.records) else self.step
            d["executed_block_length"] = end - d["env_step"]
        n = len(self.records)
        return dict(
            **audit,
            prompt_mode=self.mode,
            goal_steps=self.goal_steps,
            goal_radius=self.radius,
            action_format_rate=sum(d["action_format_valid"] for d in self.records) / n,
            added_text_tokens=sum(d["added_text_tokens"] for d in self.records),
            parse_failures=sum(d["parse_failed"] for d in self.records),
        )
