"""CPU checks for paired memory-policy estimates and common episode bins."""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts/research"), *sys.path]):
    from phase2_stats import ARMS, summarize


def episode(outcomes, steps=50, latency=10, peak=20):
    return {
        arm: {
            "success": success,
            "spl": success * 0.5,
            "distance_to_goal": 5 - 4 * success,
            "oracle_success": success,
            "steps": steps if arm == "B0_native" else 99,
            "ms_per_step": latency,
            "peak_mb": peak,
        }
        for arm, success in zip(ARMS, outcomes)
    }


class Phase2StatsTests(unittest.TestCase):
    def test_paired_intervals_and_binary_discordance(self):
        rows = {
            ("a", "1"): episode([0, 1, 1, 0]),
            ("b", "1"): episode([1, 0, 0, 0]),
            ("a", "2"): episode([0, 1, 1, 1]),
        }
        report = summarize(rows, 42)
        self.assertEqual((report["episodes"], report["draws"]), (3, 5000))
        self.assertEqual(report, json.loads(json.dumps(report, allow_nan=False)))
        self.assertEqual(report, summarize(dict(reversed(list(rows.items()))), 42))
        pairs = report["contrasts"]
        self.assertEqual(set(pairs), {"B2-B0", "B2-B1", "B2-B3", "B1-B0"})
        sr = pairs["B2-B0"]["success"]
        self.assertEqual((sr["wins"], sr["losses"]), (2, 1))
        self.assertAlmostEqual(sr["delta"], 1 / 3)
        self.assertAlmostEqual(pairs["B2-B3"]["distance_to_goal"]["delta"], -4 / 3)
        self.assertAlmostEqual(pairs["B1-B0"]["spl"]["delta"], 1 / 6)
        # B2 and B1 vary together. Independent draws would give a spurious interval.
        control = pairs["B2-B1"]["success"]
        self.assertEqual((control["delta"], control["lo"], control["hi"]), (0, 0, 0))

    def test_each_arm_uses_b0_steps_at_bin_boundaries(self):
        rows = {("a", str(n)): episode([0, 0, n >= 100, 0], steps=n) for n in (49, 50, 99, 100)}
        bins = summarize(rows, 1)["baseline_step_bins"]
        self.assertEqual({k: v["episodes"] for k, v in bins.items()}, {"<50": 1, "50-99": 2, ">=100": 1})
        self.assertEqual(bins[">=100"]["means"]["B2_target_slice"]["success"], 1)
        self.assertEqual(bins["50-99"]["means"]["B2_target_slice"]["success"], 0)

    def test_efficiency_weighting_and_singleton(self):
        rows = {("a", "1"): episode([1] * 4, steps=10)}
        report = summarize(rows, 1)
        sr = report["contrasts"]["B2-B0"]["success"]
        self.assertEqual((sr["lo"], sr["hi"]), (None, None))
        self.assertEqual(report["baseline_step_bins"][">=100"]["episodes"], 0)
        rows["b", "1"] = episode([0] * 4, steps=30, latency=30, peak=60)
        report = summarize(rows, 1)
        self.assertEqual(report["means"]["B0_native"]["ms_per_step"], 20)
        self.assertEqual(report["means"]["B0_native"]["peak_mb"], 40)
        self.assertEqual(
            report["efficiency"]["B0_native"],
            {"weighted_ms_per_step": 25, "max_ms_per_step": 30, "max_peak_mb": 60},
        )

    def test_reject_incomplete_arms_and_invalid_metrics(self):
        for rows in [{}, {("a", "1"): episode([1] * 3)}]:
            with self.assertRaises(ValueError):
                summarize(rows, 1)
        for metric, value in [
            ("steps", 0),
            ("steps", 1.5),
            ("success", 0.5),
            ("spl", 1.1),
            ("ms_per_step", float("nan")),
            ("peak_mb", float("inf")),
        ]:
            row = episode([1] * 4)
            row["B0_native"][metric] = value
            with self.subTest(metric=metric, value=value), self.assertRaises(ValueError):
                summarize({("a", "1"): row}, 1)
