"""Episode-local C1 history selector. Keep native RGB, vision, fusion and RoPE paths."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

from a14_instruction_counterfactual_probe import frame_span, observe_sdpa
from phase21_temporal_selection import (
    ARMS,
    attention_event,
    azimuth,
    motion,
    select_history,
    shadow_choices,
)


@contextmanager
def observe_prompt(model, span, heads):
    """Read only the first language forward of one generate(), never cached decode."""
    import torch

    if model.training or model.config.text_config._attn_implementation != "sdpa" or not heads:
        raise ValueError("Expected eval mode, SDPA and a nonempty head set")
    layers = sorted({layer for layer, _ in heads})
    language = model.model.language_model
    forward = language.forward
    result = {}

    def read(*args, **kwargs):
        if result:
            return forward(*args, **kwargs)
        with observe_sdpa(model, torch.nn.functional, span, layers=layers) as weights:
            output = forward(*args, **kwargs)
        result["azimuth"] = azimuth(weights, heads)
        return output

    with patch.object(language, "forward", read):
        yield result
    if not result:
        raise RuntimeError("No SDPA prefill observed")


class TemporalPolicy:
    """Select before generation, publish the current event only after generation."""

    def __init__(self, agent, arm, heads, settings, turn_angle):
        if (
            arm not in ARMS
            or agent.max_memory_images != settings.k
            or agent.memory_pool_window_frames != settings.window
        ):
            raise ValueError("Inconsistent temporal policy configuration")
        self.agent, self.arm, self.heads = agent, arm, heads
        self.settings, self.turn_angle = settings, turn_angle
        self.native_select = agent._select_image_indices
        self.generate = agent.model.generate
        self.records = []
        self.interval = []
        self.step = 0
        self.generate_calls = 0
        self.pending = self.previous = None
        self.stack = ExitStack()

    def __enter__(self):
        if self.agent.rgb_history or self.step:
            raise RuntimeError("Expected a freshly reset agent")
        self.stack.enter_context(patch.object(self.agent, "_select_image_indices", self._select))
        self.stack.enter_context(patch.object(self.agent.model, "generate", self._generate))
        return self

    def __exit__(self, *exc):
        self.stack.close()

    def _select(self):
        if self.pending is not None or len(self.agent.rgb_history) != self.step + 1:
            raise RuntimeError("Unexpected image selection outside a fresh decision")
        native = self.native_select() if self.arm == "T0" else None
        row = select_history(self.arm, self.step, self.records, self.settings, native)
        if self.arm == "T3" and self.settings.shadow:
            row["shadow"] = shadow_choices(row, self.records, self.settings)
        self.pending = row
        return [*row["history_steps"], self.step]

    def _generate(self, **inputs):
        self.generate_calls += 1
        row = self.pending
        if row is None or int(inputs["image_num_images"].item()) != row["n_selected"] + 1:
            raise RuntimeError("Unplanned prefill or image count mismatch")
        span = frame_span(inputs, self.agent.model.config)
        inputs.update(num_beams=1, use_cache=True, disable_compile=True, do_sample=False)
        yaw, amount = motion(self.interval, self.turn_angle)
        row.update(yaw_delta=yaw, turn_amount=amount)
        if self.arm == "T3":
            with observe_prompt(self.agent.model, span, self.heads) as readout:
                result = self.generate(**inputs)
            p = readout["azimuth"]
            row.update(attention_event(p, self.previous, yaw, self.settings.compensate))
            self.previous = p
        else:
            result = self.generate(**inputs)
        self.records.append(row)
        self.interval.clear()
        self.pending = None
        return result

    def act(self, obs, info, episode_id):
        if len(self.agent.rgb_history) != self.step:
            raise RuntimeError("Missing executed action or incorrect frame index")
        action = self.agent.act(obs, info, episode_id)
        if self.pending is not None or len(self.agent.rgb_history) != self.step + 1:
            raise RuntimeError("Incomplete native decision")
        return action

    def executed(self, action):
        """Called only after env.step succeeds. Never inspect the pending action queue."""
        if len(self.agent.rgb_history) != self.step + 1:
            raise RuntimeError("Unexpected action outside an environment step")
        self.interval.append(action)
        self.step += 1

    def audit(self):
        auxiliary = self.generate_calls - len(self.agent.model_generated_actions)
        if auxiliary or not self.records or len(self.records) != self.generate_calls:
            raise RuntimeError("Expected exactly one generate call per native decision")
        slots = sum(r["n_selected"] for r in self.records)
        return {
            "replans": len(self.records),
            "auxiliary_prefills": auxiliary,
            "history_slots": slots,
            "history_tokens": 70 * slots,
            "decisions": self.records,
        }
