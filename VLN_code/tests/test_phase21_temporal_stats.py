"""Stopping, exposure and paired bootstrap checks."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(
    sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts/research"), *sys.path]
):
    import phase21_temporal_stats as stats
    from phase21_temporal_selection import ARMS


def outcome(success, n=2):
    stop = stats.stop_metrics([1] * (n - 1) + [0], 1, success, 1, 500)
    decisions = [
        {
            "n_candidates": i,
            "n_replan_candidates": i,
            "selection_triggered": i > 5,
            "event_steps": [],
            "event_fallback_count": 0,
        }
        for i in range(n)
    ]
    return dict(
        **stop,
        success=success,
        oracle_success=1,
        spl=success * 0.9,
        distance_to_goal=1.0,
        steps=n,
        replans=n,
        decisions=decisions,
        peak_mb=80.0,
        ms_per_step=200.0,
        ms_per_replan=200.0,
        seconds_per_episode=0.2 * n,
        wall_seconds=0.3 * n,
        mean_history_frames=1.0,
        mean_history_tokens=70.0,
    )


class StatsTests(unittest.TestCase):
    def test_stop_timeout_and_fixed_horizon(self):
        timeout = stats.stop_metrics([1] * 500, 51, 0, 1, 500)
        self.assertTrue(timeout["timeout_500"])
        self.assertTrue(timeout["oracle_fail_timeout"])
        self.assertFalse(timeout["oracle_at_50"])
        self.assertTrue(timeout["oracle_at_100"])
        self.assertEqual(timeout["post_reach_steps"], 449)
        stopped = stats.stop_metrics([1] * 499 + [0], 0, 0, 1, 500)
        self.assertFalse(stopped["timeout"])
        self.assertTrue(stopped["oracle_fail_stop"])
        self.assertEqual(stopped["oracle_gap"], 1)
        self.assertIsNone(stats.stop_metrics([0], None, 0, 0, 500)["post_reach_steps"])
        with self.assertRaises(ValueError):
            stats.stop_metrics([1, 0, 1], None, 0, 0, 500)

    def test_bootstrap_and_matched_contrasts(self):
        results = {i: {a: outcome(int(a == "T3"), n) for a in ARMS} for i, n in enumerate((2, 8))}
        report = stats.summarize(results, ARMS, 42)
        self.assertEqual(report, stats.summarize(results, ARMS, 42))
        self.assertEqual(report["draws"], 5000)
        self.assertEqual(len(report["contrasts"]), 5)
        self.assertEqual(
            report["contrasts"]["T3-T2"]["success"],
            {"delta": 1, "lo": 1, "hi": 1, "wins": 2, "losses": 0},
        )
        diag = report["diagnostics"]["T0"]
        self.assertEqual(diag["episode_trigger_coverage"], 0.5)
        self.assertAlmostEqual(diag["episode_mean_trigger_rate"], 0.125)
        self.assertAlmostEqual(diag["trigger_rate"], 0.2)
        self.assertEqual(diag["oracle_fail_stop_count"], 2)
        self.assertEqual(report["means"]["T0"]["oracle_gap"], 1)
        del results[0]["T0"]
        with self.assertRaises(ValueError):
            stats.summarize(results, ARMS, 42)

    def test_opposite_pairs_and_single_episode(self):
        arms = ("T1", "T3")
        results = {i: {"T1": outcome(i), "T3": outcome(1 - i)} for i in range(2)}
        sr = stats.summarize(results, arms, 42)["contrasts"]["T3-T1"]["success"]
        self.assertEqual(sr, {"delta": 0, "lo": -1, "hi": 1, "wins": 1, "losses": 1})
        del results[1]
        sr = stats.summarize(results, arms, 42)["contrasts"]["T3-T1"]["success"]
        self.assertIsNone(sr["lo"])
        self.assertEqual(sr["delta"], 1)

    def test_shadow_empty_denominator_and_conditional_rates(self):
        row = outcome(1, 7)
        for i, d in enumerate(row["decisions"]):
            d["shadow"] = {
                "overlap_t3_t1": None if not i else (0.6 if i > 5 else 1),
                "event_overlap_t3_t2": 0 if i > 5 else None,
            }
        d = stats.diagnostics([row])
        self.assertAlmostEqual(d["shadow_all"]["overlap_t3_t1"], 5.6 / 6)
        self.assertEqual(d["shadow_triggered"]["overlap_t3_t1"], 0.6)
        self.assertEqual(d["shadow_all"]["event_overlap_t3_t2"], 0)
