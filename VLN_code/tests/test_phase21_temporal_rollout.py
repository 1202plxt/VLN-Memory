"""Sample-prefix consistency, CLI protocol, simulated paired episodes and recovery."""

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
import test_phase21_temporal_memory as helpers

with patch.object(
    sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts/research"), *sys.path]
):
    import phase21_temporal_rollout as driver


class Environment:
    def reset(self):
        self.episode_over = False
        self.n = 0
        return {"rgb": np.zeros((2, 4, 3), dtype=np.uint8)}

    def get_metrics(self):
        return {"oracle_success": self.n >= 3, "success": 0, "spl": 0, "distance_to_goal": 4}

    def step(self, action):
        self.n += 1
        self.episode_over = self.n == 16
        return {}


class RolloutTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.dataset = root / "episodes.json.gz"
        self.out = root / "out"
        self.reference = root / "reference.json"
        model = root / "model"
        model.mkdir()
        with gzip.open(self.dataset, "wt") as f:
            json.dump(
                {
                    "episodes": [
                        {
                            "scene_id": "scene.glb",
                            "episode_id": i,
                            "instruction": {
                                "instruction_text": "go",
                                "language": "hi-IN" if i == 202 else "en-US",
                            },
                        }
                        for i in range(203)
                    ]
                },
                f,
            )
        self.argv = [
            "--dataset",
            str(self.dataset),
            "--episodes",
            "2",
            "--scenes-dir",
            str(root),
            "--checkpoint",
            str(model),
            "--out",
            str(self.out),
            "--attn-implementation",
            "sdpa",
        ]
        quiet = patch("builtins.print")
        quiet.start()
        self.addCleanup(quiet.stop)

    def test_real_sampler_and_exact_reference_prefix(self):
        sample = driver.phase2_rollout.sample_episodes
        keys = sample(self.dataset, 200, 42)
        self.assertNotIn(("scene", "202"), keys)
        self.assertEqual(keys[:50], sample(self.dataset, 50, 42))
        spec = {
            "seed": 42,
            "split": "val_unseen",
            "inputs": {"source": driver.sha256(self.dataset)},
            "episodes": keys,
        }
        self.reference.write_text(json.dumps(spec))
        argv = self.argv + ["--plan-only", "--reference-protocol", str(self.reference)]
        with patch.object(driver.phase2_rollout, "sample_episodes", wraps=sample) as sampler:
            for count in (50, 200):
                driver.main([*argv, "--episodes", str(count)])
                sampler.assert_called_with(self.dataset.resolve(), count, 42)
        self.assertFalse(self.out.exists())
        spec["episodes"] = keys[::-1]
        self.reference.write_text(json.dumps(spec))
        with self.assertRaisesRegex(ValueError, "prefix"):
            driver.main(argv)

    def test_reuse_phase2_paths_without_habitat(self):
        args = driver.parse_args(self.argv)
        keys = driver.phase2_rollout.sample_episodes(self.dataset, 200, 42)
        base = SimpleNamespace(**vars(args), history_source="replan", b0_replan_history=False)
        old = driver.phase2_rollout.protocol(base, keys, helpers.HEADS)
        driver.write_json(self.reference, old)
        argv = [
            "--reference-protocol",
            str(self.reference),
            "--attn-implementation",
            "sdpa",
            "--plan-only",
        ]
        restored = driver.parse_args(argv)
        for name in ("dataset", "checkpoint", "scenes_dir", "exp_config"):
            self.assertEqual(getattr(restored, name), getattr(args, name))
        driver.main(argv)
        self.assertFalse(self.out.exists())

    def test_sdpa_budget_flags_and_arms(self):
        args = driver.parse_args(self.argv)
        self.assertEqual(args.settings, driver.Settings())
        for extra in (
            [],
            ["--attn-implementation", "eager"],
            ["--attn-implementation", "sdpa", "--arms", "T0,T0"],
            ["--attn-implementation", "sdpa", "--coverage-slots", "4"],
        ):
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                driver.parse_args(self.argv[:-2] + extra)
        args = driver.parse_args(
            self.argv
            + [
                "--arms",
                "T2,T3",
                "--history-k",
                "6",
                "--no-shadow-selectors",
                "--context-source",
                "all",
                "--turn-angle",
                "15",
            ]
        )
        self.assertEqual(args.arms, ("T2", "T3"))
        self.assertEqual(args.settings.slots, (2, 2, 2))
        self.assertFalse(args.settings.shadow)
        self.assertEqual(args.settings.source, "all")

    def evaluate(self, key, arm):
        agent = helpers.Agent()
        agent.reset = agent.finalize_episode = Mock()
        agent.model._panovggt_enabled = lambda: True
        env = Environment()
        env.seed = Mock()
        native = Mock()
        native.torch.cuda.max_memory_allocated.return_value = 12 * 2**20
        ep = SimpleNamespace(scene_id=key[0], episode_id=key[1])
        with (
            patch.object(helpers.memory, "frame_span"),
            patch.object(helpers.memory, "observe_prompt", helpers.fake_read),
        ):
            return driver.rollout(
                native,
                env,
                agent,
                ep,
                key,
                arm,
                driver.parse_args(self.argv),
                helpers.HEADS,
                15,
                16,
            )

    def test_episode_warm_start_and_stopping_metrics(self):
        with patch.object(driver, "perf_counter", side_effect=range(34)):
            row = self.evaluate(("scene", "1"), "T3")
        self.assertEqual(row["seconds_per_episode"], 16)
        self.assertEqual(row["wall_seconds"], 33)
        self.assertEqual(row["ms_per_replan"], 1000)
        self.assertEqual(row["peak_mb"], 12)
        self.assertEqual(row["first_reach_step"], 3)
        self.assertEqual(row["post_reach_steps"], 13)
        self.assertTrue(row["oracle_fail_timeout"])
        self.assertFalse(row["timeout_500"])
        self.assertEqual(row["auxiliary_prefills"], 0)
        self.assertIn("shadow", row["decisions"][-1])

    def test_paired_restart_and_corruption_checks(self):
        calls = []

        def evaluate(key, arm):
            calls.append(arm)
            if len(calls) == 6:
                raise RuntimeError("interrupted")
            return self.evaluate(key, arm)

        resume = [*self.argv, "--resume"]
        with patch.object(driver, "gpu_runner", return_value=nullcontext(evaluate)):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                driver.main(self.argv)
            self.assertTrue((self.out / "pairs/0000.json").is_file())
            self.assertFalse((self.out / "pairs/0001.json").exists())
            driver.main(resume)
        self.assertEqual(calls[:4], list(driver.ARMS))
        self.assertEqual(calls[-4:], ["T1", "T2", "T3", "T0"])
        summary = json.loads((self.out / "summary.json").read_text())
        self.assertEqual(summary["episodes"], 2)
        self.assertIn("shadow_triggered", summary["diagnostics"]["T3"])
        with patch.object(driver, "gpu_runner") as runner:
            driver.main(resume)
            for flag, value in [
                ("--heads", "L19H10"),
                ("--history-k", "6"),
                ("--context-source", "all"),
            ]:
                with self.assertRaisesRegex(ValueError, "protocol changed"):
                    driver.main(resume + [flag, value])
            path = self.out / "pairs/0000.json"
            saved = json.loads(path.read_text())
            saved["arms"]["T3"]["decisions"][-1]["history_steps"][-1] = 99
            path.write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, "selection audit"):
                driver.main(resume)
            runner.assert_not_called()
