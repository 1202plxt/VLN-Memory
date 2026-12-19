"""Paired inference, missing historical fields and diagnostic denominators."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import test_phase21_temporal_stats as previous

with patch.object(
    sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts/research"), *sys.path]
):
    import phase22_progress_stats as stats


def result(success, mode="time"):
    row = previous.outcome(success)
    row.update(
        prompt_mode=mode,
        added_text_tokens=10 if mode != "native" else 0,
        parse_failures=0,
        replans_in_goal=0,
        reach_without_replan=True,
        leave_goal_before_replan=True,
        first_reach_to_replan=None,
        action_format_rate=1,
    )
    for d in row["decisions"]:
        d.update(
            action_format_valid=True,
            parse_failed=False,
            added_text_tokens=row["added_text_tokens"] // 2,
            first_stop_position=None,
            stop_commit_position=None,
            first_stop_probability=0.1,
            planned_horizon=4,
            executed_block_length=1,
            mean_action_uncertainty=0.4,
        )
    return row


class StatsTests(unittest.TestCase):
    def test_matched_interactions_use_shared_draws(self):
        arms = ("T1", "T2", "T3")
        native = {i: {a: previous.outcome(i) for a in arms} for i in (0, 1)}
        treatment = {i: {"T1": result(1 - i), "T2": result(1 - i), "T3": result(1)} for i in (0, 1)}
        report = stats.summarize(treatment, arms, 42, baseline=native)
        self.assertEqual(report["draws"], 5000)
        self.assertEqual(report, stats.summarize(treatment, arms, 42, baseline=native))
        self.assertEqual(report["prompt_deltas"]["T3"]["success"]["delta"], 0.5)
        self.assertEqual(
            report["interactions"]["I_T3_T1"]["success"], {"delta": 0.5, "lo": 0, "hi": 1}
        )
        self.assertEqual(report["interactions"]["I_T3_T1"]["oracle_gap"]["delta"], -0.5)
        self.assertEqual(
            report["interactions"]["I_T2_T1"]["success"], {"delta": 0, "lo": 0, "hi": 0}
        )
        self.assertNotIn("replans_in_goal", report["prompt_deltas"]["T1"])
        self.assertEqual(report["diagnostics"]["T1"]["failed_without_replan_count"], 1)
        self.assertIsNone(report["diagnostics"]["T1"]["mean_stop_commit_position"])

    def test_standalone_and_new_native_baseline(self):
        rows = {0: {"T0": result(1)}}
        report = stats.summarize(rows, ["T0"], 42)
        self.assertNotIn("interactions", report)
        self.assertIsNone(report["mean_ci"]["T0"]["success"]["lo"])
        self.assertEqual(report["diagnostics"]["T0"]["mean_added_tokens_per_decision"], 5)
        paired = stats.summarize(rows, ["T0"], 42, baseline={0: {"T0": result(0, "native")}})
        self.assertEqual(paired["prompt_deltas"]["T0"]["added_text_tokens"]["delta"], 10)
        self.assertEqual(paired["interactions"], {})

    def test_reject_missing_or_nonfinite_pairs(self):
        rows = {0: {"T1": result(1)}}
        for baseline in (
            {},
            {0: {"T0": result(0)}},
            {0: {"T1": dict(previous.outcome(1), spl=float("nan"))}},
        ):
            with self.assertRaises(ValueError):
                stats.summarize(rows, ["T1"], 42, baseline=baseline)
