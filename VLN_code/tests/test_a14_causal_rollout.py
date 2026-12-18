"""Synthetic closed-loop test including independent actions, matching and recovery."""

import gzip
import json
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts/research"), *sys.path]):
    import a14_causal_rollout as rollout


class DesignTests(unittest.TestCase):
    def test_panel_sizes_layers_and_exclusions(self):
        for panel, counts in [("core3", {19: 1, 23: 1, 27: 1}), ("tier10", {19: 3, 23: 4, 27: 3})]:
            arms = rollout.panels(panel, 3, 42)
            self.assertEqual(arms, rollout.panels(panel, 3, 42))
            self.assertNotEqual(arms, rollout.panels(panel, 3, 43))
            self.assertEqual(arms["baseline"], ())
            if panel == "core3":
                self.assertEqual(arms["target"], ((19, 10), (23, 7), (27, 15)))
                self.assertEqual(arms["static"], ((15, 11), (15, 8), (15, 1)))
            else:
                self.assertNotIn("static", arms)
            for name in ("target", "random_1", "random_2", "random_3"):
                heads = arms[name]
                self.assertEqual(Counter(layer for layer, _ in heads), counts)
                self.assertEqual(len(heads), len(set(heads)))
                if name != "target":
                    self.assertFalse(rollout.RESERVED.intersection(heads))

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.actions = self.root / "archive.jsonl"
        self.data = self.root / "episodes.json.gz"
        self.discovery = self.root / "protocol.json"
        self.rows = [{"id": i, "scene_id": "s", "executed_action_history": [1, 0]} for i in range(8)]
        self.actions.write_text("".join(json.dumps(r) + "\n" for r in self.rows))
        self.discovery.write_text(
            json.dumps(
                {
                    "cf_mode": "random_mismatch",
                    "selected": [["s", 0, 1], ["s", "0", 2], ["s", "2", 3]],
                }
            )
        )
        with gzip.open(self.data, "wt") as f:
            json.dump(
                {
                    "episodes": [
                        {
                            "episode_id": i,
                            "scene_id": "mp3d/s/s.glb",
                            "instruction": {"instruction_text": "left"},
                        }
                        for i in range(8)
                    ]
                },
                f,
            )

    def test_exclusion_and_archive_integrity(self):
        selected = rollout.sample_archive(self.actions, self.discovery, 6, 42)
        self.assertEqual(set(selected), {("s", str(i)) for i in (1, 3, 4, 5, 6, 7)})
        subset = rollout.sample_archive(self.actions, self.discovery, 3, 42)
        self.actions.write_text("".join(json.dumps(r) + "\n" for r in reversed(self.rows)))
        self.assertEqual(subset, rollout.sample_archive(self.actions, self.discovery, 3, 42))
        with self.assertRaises(ValueError):
            rollout.sample_archive(self.actions, self.discovery, 7, 42)
        with self.actions.open("a") as f:
            f.write(json.dumps(self.rows[0]))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            rollout.sample_archive(self.actions, self.discovery, 1, 42)

    def test_plan_requires_sdpa_and_does_not_write(self):
        args = [
            "--actions-jsonl",
            str(self.actions),
            "--dataset",
            str(self.data),
            "--exclude-protocol",
            str(self.discovery),
            "--episodes",
            "6",
            "--out",
            str(self.root / "unused"),
            "--plan-only",
            "--attn-implementation",
        ]
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            rollout.main([*args, "flash_attention_2"])
        with patch.object(rollout, "run_gpu") as gpu:
            rollout.main([*args, "sdpa"])
            gpu.assert_not_called()
        self.assertFalse((self.root / "unused").exists())

    def test_resume_integrity(self):
        out = self.root / "run"
        with rollout.output_lock(out):
            rollout.check_protocol(out, {"seed": 42}, False)
        with rollout.output_lock(out, resume=True):
            rollout.check_protocol(out, {"seed": 42}, True)
            with self.assertRaisesRegex(ValueError, "protocol changed"):
                rollout.check_protocol(out, {"seed": 41}, True)


class Environment:
    def seed(self, value):
        self.last_seed = value

    def reset(self):
        self.episode_over = False
        self.steps = []
        return {"rgb": np.zeros((4, 8, 3)), "turn": False}

    def step(self, action):
        self.steps.append(action["action"])
        self.episode_over = len(self.steps) == 2
        return {"turn": self.steps[0] == 2}

    def get_metrics(self):
        success = int(self.steps == [1, 0])
        return dict(
            success=success, oracle_success=1, spl=success, path_length=1, distance_to_goal=4 - success
        )


class Policy:
    def reset(self):
        self.model_generated_actions = []

    def act(self, obs, info, episode_id):
        first = not self.model_generated_actions
        if first:
            action = 2 if self.model.heads == rollout.CORE else 1
        else:
            action = 3 if obs["turn"] else 0
        self.model_generated_actions.append(action)
        return {"action": action}

    def finalize_episode(self):
        pass


class RolloutTests(unittest.TestCase):
    def test_policy_drives_next_observation_and_resumes_complete_pairs_only(self):
        @contextmanager
        def fake_intervention(model, ops, heads):
            model.heads = heads
            yield {"replans": 2, "generated_tokens": 6, "sdpa_calls": {k: 6 for k, _ in heads}}

        native = SimpleNamespace(
            seed_all=lambda _: None, torch=SimpleNamespace(nn=SimpleNamespace(functional=None))
        )
        env, agent = Environment(), Policy()
        agent.model = SimpleNamespace()
        archive = {("s", "1"): [3, 0], ("s", "2"): [1, 0]}
        arms = rollout.panels("core3", 1, 42)
        calls = []

        def evaluate(key, heads):
            calls.append(key)
            episode = SimpleNamespace(scene_id="s", episode_id=key[1])
            return rollout.rollout(native, env, agent, episode, key, heads, 42)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(rollout, "intervene", fake_intervention),
            patch("builtins.print"),
        ):
            out = Path(tmp)
            report = rollout.run_pairs(out, archive, arms, 42, evaluate)
            self.assertEqual(env.last_seed, 42)
            self.assertEqual(len(calls), 8)
            self.assertEqual(report["baseline_action_matches"], 1)
            self.assertEqual(report["contrasts"]["baseline_minus_target"]["success"]["delta"], 1)
            pair = json.loads((out / "pairs/0000.json").read_text())["arms"]
            self.assertEqual(pair["baseline"]["executed_action_history"], [1, 0])
            self.assertEqual(pair["target"]["executed_action_history"], [2, 3])
            (out / "pairs/0001.json").unlink()
            self.assertEqual(rollout.run_pairs(out, archive, arms, 42, evaluate), report)
            self.assertEqual(calls[8:], [("s", "2")] * 4)
            self.assertEqual(report["action_changes_vs_baseline"]["target"]["first_action_count"], 2)
            self.assertEqual(report["action_changes_vs_baseline"]["static"]["any_action_count"], 0)
            pair["target"]["sdpa_calls"]["19"] = 0
            rollout.write_json(out / "pairs/0000.json", {"episode": ["s", "1"], "arms": pair})
            with self.assertRaisesRegex(ValueError, "SDPA coverage"):
                rollout.run_pairs(out, archive, arms, 42, evaluate)

    def test_rejects_different_start_no_partial_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp, patch("builtins.print"):
            out = Path(tmp)
            with self.assertRaisesRegex(RuntimeError, "starting image"):
                rollout.run_pairs(
                    out,
                    {("s", "1"): [0]},
                    rollout.panels("core3", 1, 42),
                    42,
                    lambda key, heads: {"start_rgb_sha256": str(heads), "success": 1, "steps": 1},
                )
            self.assertFalse(list((out / "pairs").iterdir()))
