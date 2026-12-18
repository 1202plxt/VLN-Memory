"""Synthetic paired trajectories, timing and atomic CPU recovery."""

import gzip
import json
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts/research"), *sys.path]):
    import phase2_rollout as driver


def outcome(arm, history_source="replan"):
    return {
        "start_rgb_sha256": "rgb",
        "executed_action_history": [1, 0],
        "steps": 2,
        "replans": 1,
        "auxiliary_prefills": 0 if (arm == driver.ARMS[0] or history_source == "replan") else 1,
        "history_slots": 0,
        "history_tokens": 0,
        "success": int(arm == driver.ARMS[2]),
        "oracle_success": 1,
        "spl": 0.0,
        "distance_to_goal": 1.0,
        "ms_per_step": 10.0,
        "peak_mb": 32.0,
    }


class RolloutTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.out = root / "out"
        self.data = root / "episodes.json.gz"
        model = root / "model"
        model.mkdir()
        self.args = [
            "--dataset",
            str(self.data),
            "--episodes",
            "2",
            "--checkpoint",
            str(model),
            "--scenes-dir",
            str(root),
            "--out",
            str(self.out),
            "--attn-implementation",
            "sdpa",
        ]
        with gzip.open(self.data, "wt") as stream:
            json.dump(
                {
                    "episodes": [
                        {
                            "scene_id": "s.glb",
                            "episode_id": i,
                            "instruction": {"instruction_text": "go", "language": lang},
                        }
                        for i, lang in enumerate([None, "en-IN", "hi-IN", "en-US"])
                    ]
                },
                stream,
            )
        quiet = patch("builtins.print")
        quiet.start()
        self.addCleanup(quiet.stop)

    def test_english_plan_and_required_sdpa(self):
        keys = driver.sample_episodes(self.data, 3, 42)
        self.assertEqual(set(keys), {("s", "0"), ("s", "1"), ("s", "3")})
        self.assertEqual(keys[:2], driver.sample_episodes(self.data, 2, 42))
        with self.assertRaises(ValueError):
            driver.sample_episodes(self.data, 4, 42)
        with patch.object(driver, "gpu_runner") as gpu:
            driver.main([*self.args, "--plan-only"])
            gpu.assert_not_called()
        self.assertFalse(self.out.exists())
        for argv in (self.args[:-2], [*self.args[:-1], "eager"]):
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                driver.main(argv)

    def test_paired_restart_and_rotation(self):
        calls = []

        def evaluate(key, arm):
            calls.append((key, arm))
            if len(calls) == 6:
                raise RuntimeError("interrupted")
            return outcome(arm)

        with patch.object(driver, "gpu_runner", return_value=nullcontext(evaluate)):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                driver.main(self.args)
            self.assertTrue((self.out / "pairs/0000.json").is_file())
            self.assertFalse((self.out / "pairs/0001.json").exists())
            self.assertFalse((self.out / "summary.json").exists())
            driver.main([*self.args, "--resume"])
        arms = driver.ARMS
        self.assertEqual(tuple(a for _, a in calls[:4]), arms)
        self.assertEqual(tuple(a for _, a in calls[-4:]), arms[1:] + arms[:1])
        self.assertEqual(len(set(calls)), 8)
        report = json.loads((self.out / "summary.json").read_text())
        self.assertEqual(report["contrasts"]["B2-B0"]["success"]["delta"], 1)
        with patch.object(driver, "gpu_runner") as gpu:
            driver.main([*self.args, "--resume"])
            with self.assertRaisesRegex(ValueError, "protocol changed"):
                driver.main([*self.args, "--resume", "--heads", "L19H10"])
            path = self.out / "pairs/0001.json"
            pair = json.loads(path.read_text())
            del pair["arms"][arms[1]]
            path.write_text(json.dumps(pair))
            with self.assertRaisesRegex(ValueError, "Missing"):
                driver.main([*self.args, "--resume"])
            gpu.assert_not_called()

    def test_rejects_different_starts_and_corrupt_audits(self):
        for field, bad in [
            ("start_rgb_sha256", "other"),
            ("auxiliary_prefills", 1),
            ("history_slots", 11),
            ("history_tokens", 69),
            ("steps", 1),
        ]:
            rows = {arm: outcome(arm, "replan") for arm in driver.ARMS}
            rows[driver.ARMS[2]][field] = bad
            with self.subTest(mode="replan", field=field), self.assertRaises(ValueError):
                driver.validate_pair(("s", "1"), rows, driver.ARMS, "replan")
        rows_all = {arm: outcome(arm, "all") for arm in driver.ARMS}
        rows_all[driver.ARMS[2]]["auxiliary_prefills"] = 0
        with self.assertRaises(ValueError):
            driver.validate_pair(("s", "1"), rows_all, driver.ARMS, "all")

    def test_live_actions_and_timing_exclude_habitat(self):
        native, agent, env, policy = Mock(), Mock(), Mock(), Mock()
        cuda = native.torch.cuda
        cuda.max_memory_allocated.return_value = 32 * 2**20
        episode = SimpleNamespace(scene_id="s.glb", episode_id=1)
        agent.model_generated_actions = ["forward"]
        env.episode_over = False
        env.reset.return_value = {"rgb": np.zeros((2, 4, 3))}
        env.get_metrics.return_value = outcome(driver.ARMS[1])
        elapsed = 0
        actions = []

        def step(action):
            nonlocal elapsed
            elapsed += 10
            actions.append(action["action"])
            env.episode_over = len(actions) == 2
            return {"rgb": np.ones((2, 4, 3))}

        def act(obs, info, eid):
            nonlocal elapsed
            elapsed += 0.01
            return {"action": 1 - int(obs["rgb"].mean())}

        env.step.side_effect = step
        policy.act.side_effect = act
        policy.audit.return_value = {
            "replans": 1,
            "auxiliary_prefills": 0,
            "history_slots": 0,
            "history_tokens": 0,
        }
        args = (
            native,
            env,
            agent,
            lambda *a, **kw: nullcontext(policy),
            episode,
            ("s", "1"),
            driver.ARMS[1],
            (),
            42,
        )
        with patch.object(driver, "perf_counter", side_effect=lambda: elapsed):
            driver.rollout(*args, warmup=True)
            env.step.assert_not_called()
            row = driver.rollout(*args)
        self.assertEqual(agent.reset.call_count, 2)
        self.assertEqual(actions, [1, 0])
        self.assertEqual(row["executed_action_history"], actions)
        self.assertAlmostEqual(row["ms_per_step"], 10)
        self.assertEqual(row["peak_mb"], 32)
        self.assertEqual(cuda.reset_peak_memory_stats.call_count, 2)
