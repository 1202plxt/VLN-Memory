"""Exercise the Phase 2.1 archive format, split runs, checkpoint switching and resume."""

import json
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import test_phase21_temporal_rollout as previous
import test_phase22_progress_stats as fixtures

with patch.object(
    sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts/research"), *sys.path]
):
    import phase22_progress_rollout as driver
    from phase21_temporal_selection import Settings, select_history, shadow_choices


def episode(arm, mode=None):
    row = fixtures.result(1, mode) if mode else fixtures.previous.outcome(0)
    row.update(
        start_rgb_sha256="start",
        turn_angle=15,
        episode_limit=500,
        panovggt_enabled=True,
        history_slots=1,
        auxiliary_prefills=0,
        history_tokens=70,
        executed_action_history=[1, 0],
        mean_history_frames=0.5,
        mean_history_tokens=35,
    )
    decisions = []
    for i, d in enumerate(row["decisions"]):
        d.update(
            select_history(arm, i, decisions, Settings(), list(range(i + 1))),
            turn_amount=0,
            yaw_delta=0,
        )
        if arm == "T3":
            d["shadow"] = shadow_choices(d, decisions, Settings())
        decisions.append(d)
    if mode:
        row.update(
            goal_steps=[1, 2],
            replans_in_goal=1,
            reach_without_replan=False,
            leave_goal_before_replan=False,
            first_reach_to_replan=0,
        )
    return row


class RolloutTests(unittest.TestCase):
    def setUp(self):
        previous.RolloutTests.setUp(self)
        self.root = self.out.parent
        self.archive = self.root / "p21"
        self.base = self.root / "base"
        self.base.mkdir()
        self.calls = []

        def runner(args, keys, heads):
            def evaluate(key, arm):
                self.calls.append((key, arm))
                return episode(arm, args.prompt_mode)

            return nullcontext(evaluate)

        gpu = patch.object(driver, "gpu_runner", runner)
        gpu.start()
        self.addCleanup(gpu.stop)
        with patch.object(
            driver.temporal, "gpu_runner", return_value=nullcontext(lambda key, arm: episode(arm))
        ):
            driver.temporal.main([*self.argv, "--episodes", "200", "--out", str(self.archive)])
        self.common = [
            "--reference-protocol",
            str(self.archive / "protocol.json"),
            "--episodes",
            "2",
            "--attn-implementation",
            "sdpa",
        ]

    def launch(self, name, *extra):
        driver.main([*self.common, "--out", str(self.root / name), *map(str, extra)])
        return json.loads((self.root / name / "summary.json").read_text())

    def test_phase21_prefix_and_protocol_guard(self):
        for n in ("50", "200"):
            driver.main(
                [
                    *self.common,
                    "--episodes",
                    n,
                    "--plan-only",
                    "--baseline-results",
                    str(self.archive),
                ]
            )
        self.assertFalse(self.calls)
        with self.assertRaisesRegex(ValueError, "prefix"):
            driver.main([*self.common, "--seed", "1", "--plan-only"])
        for option, value in (
            ("--checkpoint", self.base),
            ("--heads", "L19"),
            ("--history-k", "6"),
        ):
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                self.launch("bad", "--baseline-results", self.archive, option, value)
        self.assertFalse(self.calls)
        self.assertFalse((self.root / "bad").exists())

    def test_step_b_reads_step_a_without_repeating_runs(self):
        a = self.launch("a", "--arms", "T0,T1", "--baseline-results", self.archive / "pairs")
        self.assertEqual(set(a["prompt_deltas"]), {"T0", "T1"})
        self.assertFalse(a["interactions"])
        self.calls.clear()
        flags = [
            "--arms",
            "T2,T3",
            "--companion-results",
            self.root / "a",
            "--baseline-results",
            self.archive,
        ]
        b = self.launch("b", *flags)
        self.assertEqual([a for _, a in self.calls], ["T2", "T3", "T3", "T2"])
        self.assertEqual(set(b["means"]), {"T0", "T1", "T2", "T3"})
        self.assertEqual(set(b["interactions"]), {"I_T3_T1", "I_T2_T1"})
        self.calls.clear()
        self.assertEqual(b, self.launch("b", *flags, "--resume"))
        self.assertFalse(self.calls)
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            self.launch("mixed", *flags, "--prompt-mode", "motion")
        with self.assertRaisesRegex(ValueError, "disjoint"):
            self.launch("dup", "--companion-results", self.root / "a")

    def test_base_standalone_and_matching_native(self):
        flags = ["--checkpoint", self.base]
        for mode in ("native", "time"):
            report = self.launch(mode, *flags, "--prompt-mode", mode)
            self.assertNotIn("prompt_deltas", report)
        paired = self.launch("paired", *flags, "--baseline-results", self.root / "native")
        self.assertIn("replans_in_goal", paired["prompt_deltas"]["T2"])
        with self.assertRaisesRegex(ValueError, "protocol changed"):
            self.launch("time", *flags, "--resume", "--prompt-mode", "uniform_time")

    def test_corruption_and_different_start_rejected(self):
        path = self.archive / "pairs/0000.json"
        data = json.loads(path.read_text())
        for row in data["arms"].values():
            row["start_rgb_sha256"] = "wrong_start"
        driver.write_json(path, data)
        with self.assertRaisesRegex(ValueError, "start_rgb"):
            self.launch("bad", "--baseline-results", self.archive)
        data["protocol_sha256"] = "bad"
        driver.write_json(path, data)
        with self.assertRaisesRegex(ValueError, "protocol"):
            self.launch("bad2", "--baseline-results", self.archive)

    def test_reject_eager_and_missing_companion(self):
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            driver.parse_args([*self.common[:-1], "eager"])
        with self.assertRaisesRegex(ValueError, "companion"):
            self.launch("missing", "--arms", "T2,T3", "--baseline-results", self.archive)
