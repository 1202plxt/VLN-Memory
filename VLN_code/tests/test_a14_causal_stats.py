"""CPU checks for closed-loop episode alignment and paired uncertainty."""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts/research"), *sys.path]):
    from a14_causal_stats import summarize


ARMS = ("baseline", "target", "static", "random_1", "random_2")


def outcomes(*successes):
    return {
        arm: {
            "success": s,
            "spl": 0.5 * s,
            "oracle_success": s,
            "distance_to_goal": 4 - 3 * s,
            "path_length": 10,
            "steps": 20,
        }
        for arm, s in zip(ARMS, successes)
    }


class PairedSummaryTests(unittest.TestCase):
    def test_contrast_sign_and_random_sets_are_repeated_conditions(self):
        results = {
            ("a", "1"): outcomes(1, 0, 1, 1, 0),
            ("a", "2"): outcomes(0, 1, 1, 1, 1),
            ("b", "1"): outcomes(1, 0, 0, 0, 1),
        }
        report = summarize(results, ARMS, 42)
        self.assertEqual(report, json.loads(json.dumps(report, allow_nan=False)))
        self.assertEqual((report["episodes"], report["draws"]), (3, 5000))
        self.assertAlmostEqual(report["means"]["random_mean"]["success"], 2 / 3)
        pairs = report["contrasts"]
        baseline = pairs["baseline_minus_target"]
        self.assertEqual((baseline["success"]["wins"], baseline["success"]["losses"]), (2, 1))
        self.assertAlmostEqual(baseline["success"]["delta"], 1 / 3)
        self.assertAlmostEqual(baseline["distance_to_goal"]["delta"], -1)
        self.assertAlmostEqual(pairs["static_minus_target"]["spl"]["delta"], 1 / 6)
        control = pairs["random_mean_minus_target"]["success"]
        self.assertAlmostEqual(control["delta"], 1 / 3)
        self.assertEqual((control["lo"], control["hi"]), (0, 0.5))
        self.assertNotIn("wins", control)
        self.assertEqual(report, summarize(dict(reversed(list(results.items()))), ARMS, 42))

    def test_bootstrap_preserves_pairing_and_can_omit_static(self):
        results = {("a", str(i)): outcomes(s, s, s, 1 - s, s) for i, s in enumerate([0, 1, 1, 0])}
        arms = [a for a in ARMS if a != "static"]
        for row in results.values():
            del row["static"]
        pairs = summarize(results, arms, 7)["contrasts"]
        self.assertNotIn("static_minus_target", pairs)
        sr = pairs["baseline_minus_target"]["success"]
        self.assertEqual((sr["delta"], sr["lo"], sr["hi"]), (0, 0, 0))

    def test_single_episode_has_no_interval(self):
        report = summarize({("s", "1"): outcomes(1, 0, 1, 1, 0)}, ARMS, 42)
        sr = report["contrasts"]["baseline_minus_target"]["success"]
        self.assertEqual((sr["delta"], sr["lo"], sr["hi"]), (1, None, None))

    def test_incomplete_or_invalid_data_cannot_bias_pairs(self):
        key = ("a", "1")
        row = outcomes(1, 0, 1, 1, 0)
        for results, arms in [
            ({}, ARMS),
            ({key: row}, ARMS + ("target",)),
            ({key: row}, ARMS[:-1]),
            ({key: outcomes(1, 0, 1, 1)}, ARMS),
        ]:
            with self.subTest(arms=arms), self.assertRaises(ValueError):
                summarize(results, arms, 42)
        for value in [None, float("nan"), float("inf"), 0.2]:
            row["target"]["success"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                summarize({key: row}, ARMS, 42)
        del row["target"]["success"]
        with self.assertRaises(ValueError):
            summarize({key: row}, ARMS, 42)
