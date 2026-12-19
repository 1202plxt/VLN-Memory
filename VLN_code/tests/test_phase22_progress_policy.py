"""Native agent, tiny offline Qwen3.5 + PanoVGGT, synthetic tokenizer and RGB."""

import os
import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import test_phase2_memory as fixtures

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT / "scripts/research"), *sys.path]):
    import phase22_progress_policy as policy
    from phase2_selection import parse_heads
    from phase21_temporal_selection import Settings


class GoalTests(unittest.TestCase):
    def trace(self, inside, plans, steps=8):
        return policy.goal_metrics(
            {
                "steps": steps,
                "first_reach_step": min(inside, default=None),
                "goal_steps": inside,
                "decisions": [{"env_step": i} for i in plans],
            }
        )

    def test_crossing_goal_inside_action_block(self):
        result = self.trace([2, 3], [0, 4])
        self.assertEqual(result["first_reach_to_replan"], 2)
        self.assertTrue(result["leave_goal_before_replan"])
        self.assertTrue(result["reach_without_replan"])
        result = self.trace([2, 3, 6, 7], [0, 4, 6])
        self.assertTrue(result["leave_goal_before_replan"])
        self.assertFalse(result["reach_without_replan"])
        self.assertEqual(result["replans_in_goal"], 1)

    def test_initial_terminal_and_no_reach(self):
        self.assertEqual(self.trace([0], [0])["first_reach_to_replan"], 0)
        self.assertFalse(self.trace([], [0])["reach_without_replan"])
        self.assertFalse(self.trace([1, 2, 3], [0, 2])["leave_goal_before_replan"])
        self.assertTrue(self.trace([2], [0])["leave_goal_before_replan"])
        row = policy.finish_episode(
            {
                "steps": 1,
                "first_reach_step": 1,
                "decisions": [{"env_step": 0}],
                "goal_steps": [],
                "goal_radius": 3,
                "distance_to_goal": 3,
            }
        )
        self.assertTrue(row["reach_without_replan"])
        self.assertIsNone(row["first_reach_to_replan"])
        self.assertFalse(row["leave_goal_before_replan"])

    def test_strict_action_format(self):
        self.assertTrue(policy.valid_format("forward left " + "stop " * 16))
        for bad in (
            "forward " * 17,
            "forward " * 19,
            "stop " + "right " * 17,
            "think " + "forward " * 17,
        ):
            self.assertFalse(policy.valid_format(bad))


def load_native():
    # Import real template, parser and queue code without installing Habitat or training packages.
    stubs = {
        "habitat": NS(Env=None),
        "habitat.core.agent": NS(Agent=object),
        "habitat.utils.visualizations": NS(maps=None),
        "habitat.utils.visualizations.utils": NS(images_to_video=None),
        "habitat_extensions": NS(measures=None, task=None),
        "habitat_baselines.config.default": NS(get_config=None),
        "habitat.config.default_structured_configs": NS(
            CollisionsMeasurementConfig=None, FogOfWarConfig=None, TopDownMapMeasurementConfig=None
        ),
        "peft": NS(PeftModel=None),
        "torchvision.transforms": NS(functional=None),
    }
    with (
        patch.dict(sys.modules, stubs),
        patch.dict(os.environ, {}),
        patch.object(sys, "path", [str(ROOT / "src/panovln"), *sys.path]),
    ):
        from src.eval import eval as native
    return native


class TinyProcessor:
    """Expand each image at the native grid, using a small vocabulary for ordinary text."""

    all_special_ids = (0,)
    actions = ("stop", "forward", "left", "right")

    def encode(self, text, **kw):
        if text.strip() in self.actions:
            return [4 + self.actions.index(text.strip())]
        return [16 + ord(c) % 48 for c in text]

    def apply_chat_template(self, messages, **kw):
        return "".join(item.get("text", "<image>") for m in messages for item in m["content"])

    def __call__(self, text, images, **kwargs):
        import torch
        from transformers import BatchFeature

        self.rendered = text[0]
        parts = self.rendered.split("<image>")
        assert len(parts) == len(images) + 1
        ids = self.encode(parts[0])
        for i, part in enumerate(parts[1:]):
            size = 360 if i == len(images) - 1 else 70
            ids.extend([12] + [10] * size + [13] + self.encode(part))
        x = fixtures.TinyModelTests.prompt(len(images) - 1)
        ids = torch.tensor([ids])
        x.update(
            input_ids=ids, attention_mask=torch.ones_like(ids), mm_token_type_ids=(ids == 10).int()
        )
        return BatchFeature(x)

    def batch_decode(self, rows, **kwargs):
        return [" ".join(self.actions[int(t) - 4] for t in row) for row in rows]


@unittest.skipUnless(fixtures.HAS_MODEL, "Tiny model requires torch and transformers")
class TinyPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.TinyModelTests.setUpClass.__func__(cls)
        cls.native = load_native()

    def run_mode(self, mode):
        import torch

        native = self.native
        agent = object.__new__(native.PanoVLN_Agent)
        agent.model = self.model
        agent.processor = agent.tokenizer = TinyProcessor()
        agent.device = "cpu"
        agent.save_topdown = False
        agent.collision_recovery = native.CollisionRecovery(0)
        agent.erp_top_crop_degrees = agent.erp_bottom_crop_degrees = 20
        agent.actions_per_replan = "uncertainty"
        agent.action_token_lookup = native.build_action_token_lookup(agent.tokenizer)
        agent.replan_action_range = (4, 8)
        agent.uncertainty_budget = 1e-6
        agent.stop_commit_max_actions = 10
        agent.eos_token_id = agent.pad_token_id = 0
        agent.max_memory_images = 5
        agent.memory_pool_window_frames = 100
        agent.reset()
        args = (agent, "T3", parse_heads("tier10"), Settings(), 15)
        outputs = []
        generate = agent.model.generate

        def constrained(**kw):
            # Force canonical tokens for the random model. Compare raw, unprocessed logits below.
            start = kw["input_ids"].size(1)
            target = ([6] + [5] * 17) if not outputs else ([5] * 4 + [4] * 14)
            kw.update(
                max_new_tokens=18,
                prefix_allowed_tokens_fn=lambda b, ids: [target[len(ids) - start]],
            )
            result = generate(**kw)
            outputs.append(result)
            return result

        positions = []

        def trace(module, args, kw):
            if kw["position_ids"].size(-1) > 1:
                positions.append(kw["position_ids"].clone())

        obs = {"rgb": np.zeros((12, 30, 3), dtype=np.uint8), "instruction": {"text": "go"}}
        with ExitStack() as stack:
            stack.enter_context(
                patch.object(
                    native, "preprocess_panovggt_current_image", lambda rgb: torch.ones(3, 8, 16)
                )
            )
            stack.enter_context(patch.object(agent.model, "generate", constrained))
            stack.callback(
                agent.model.model.language_model.register_forward_pre_hook(
                    trace, with_kwargs=True
                ).remove
            )
            adapter = (
                policy.TemporalPolicy(*args)
                if mode is None
                else policy.ProgressPolicy(*args, mode=mode, radius=3)
            )
            stack.enter_context(adapter)
            # Two replans separated by three queued steps.
            for step in range(5):
                action = adapter.act(obs, {"distance_to_goal": 2 if step == 2 else 4}, 1)
                adapter.executed(action["action"])
            audit = adapter.audit()
        self.assertEqual(audit["auxiliary_prefills"], 0)
        self.assertEqual(agent.model_parsed_action_sequences, [[2] + [1] * 17, [1] * 4 + [0] * 14])
        self.assertEqual(len(outputs), 2)
        self.assertEqual(len(positions), 2)
        return outputs[-1], positions[-1], agent.processor.rendered, audit

    def test_native_matches_phase21_and_modified_prompts_keep_visual_geometry(self):
        import torch

        orig, pos, text, _ = self.run_mode(None)
        for mode in ("native", "time", "uniform_time", "motion"):
            out, actual, rendered, audit = self.run_mode(mode)
            self.assertTrue(all(torch.isfinite(x).all() for x in out.logits))
            if mode == "native":
                self.assertEqual(rendered, text)
                torch.testing.assert_close(out.sequences, orig.sequences, rtol=0, atol=0)
                for x, y in zip(out.logits, orig.logits):
                    torch.testing.assert_close(x, y, rtol=0, atol=0)
            self.assertEqual(audit["action_format_rate"], 1)
            self.assertEqual(audit["decisions"][-1]["stop_commit_position"], 5)
            self.assertEqual(rendered.count("<image>"), text.count("<image>"))
            if mode != "native":
                self.assertGreater(audit["added_text_tokens"], 0)
                self.assertIn(
                    "<image>\nHistory ages in executed steps, oldest to newest: [4].", rendered
                )
                if mode == "motion":
                    self.assertIn("[+15]", rendered)
                ids = out.sequences[0, : actual.size(-1)]
                old_ids = orig.sequences[0, : pos.size(-1)]
                # Relative 3-axis positions inside the 70/360 grids must be unchanged.
                for grid, base in zip(
                    (ids == 10).nonzero().flatten().split([70, 360]),
                    (old_ids == 10).nonzero().flatten().split([70, 360]),
                ):
                    torch.testing.assert_close(
                        actual[1:, 0, grid] - actual[1:, 0, grid[:1]],
                        pos[1:, 0, base] - pos[1:, 0, base[:1]],
                    )
            self.assertEqual(actual.shape[0], 4)
            torch.testing.assert_close(actual[0, 0], torch.arange(actual.size(-1)))
            self.assertEqual(actual.size(-1) - pos.size(-1), audit["added_text_tokens"])
