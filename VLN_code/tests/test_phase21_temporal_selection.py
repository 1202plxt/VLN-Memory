"""Geometry, temporal ordering and equal-budget controls."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
with patch.object(
    sys, "path", [str(ROOT / "scripts/research"), str(ROOT / "eval/panovln"), *sys.path]
):
    import phase21_temporal_selection as s
    from a14_cf_metrics import ANGLES
    from action_policy import ATOMIC_ACTION_NAMES


def history(steps):
    return [
        {"env_step": i, "turn_amount": float(i % 4), "target_score": 1 / (i + 1)} for i in steps
    ]


class GeometryTests(unittest.TestCase):
    def test_true_action_and_erp_sign(self):
        self.assertEqual(ATOMIC_ACTION_NAMES, ("stop", "forward", "left", "right"))
        self.assertEqual(s.motion([1, 2, 3, 2, 0], 15), (15, 45))
        self.assertEqual(s.motion([3], 15), (-15, 15))
        # Straight ahead lies halfway between the -6 and +6 degree columns.
        front = np.zeros(30)
        front[14:16] = 0.5
        expected = np.zeros(30)
        expected[15:18] = [0.375, 0.5, 0.125]
        yaw, _ = s.motion([2], 15)
        np.testing.assert_allclose(s.rotate(front, yaw), expected)
        self.assertAlmostEqual(expected @ ANGLES[:30], 15)
        self.assertAlmostEqual(s.rotate(front, -15) @ ANGLES[:30], -15)
        event = s.attention_event(expected, front, yaw, True)
        self.assertAlmostEqual(event["target_score"], 0)
        self.assertGreater(event["jsd_raw"], 0)
        self.assertEqual(
            s.attention_event(expected, front, yaw, False)["target_score"], event["jsd_raw"]
        )

    def test_wrap_entropy_and_extremes(self):
        first, last = np.eye(30)[[0, 29]]
        np.testing.assert_allclose(s.rotate(last, 15), 0.75 * first + 0.25 * np.roll(first, 1))
        np.testing.assert_allclose(s.rotate(first, -15), 0.75 * last + 0.25 * np.roll(last, -1))
        np.testing.assert_allclose(s.rotate(first, 360), first)
        self.assertAlmostEqual(s.jsd(first, last), 1)
        self.assertAlmostEqual(s.jsd(first, first), 0)
        self.assertAlmostEqual(s.attention_event(first, None, 0, True)["target_score"], 0)
        for yaw in range(-495, 496, 15):
            self.assertAlmostEqual(s.rotate(first, yaw).sum(), 1)
        with self.assertRaises(ValueError):
            s.motion([4], 15)

    def test_per_head_normalization_and_invalid_weights(self):
        weights = np.zeros((2, 360))
        weights[0, 359], weights[1, 0] = 100, 1
        heads = [(19, 0), (19, 1)]
        p = s.azimuth({19: weights}, heads)
        self.assertEqual((p[0], p[29]), (0.5, 0.5))
        for bad in (0, -1, np.nan, np.inf):
            weights[1, 0] = bad
            with self.assertRaises(ValueError):
                s.azimuth({19: weights}, heads)


class SelectionTests(unittest.TestCase):
    def test_all_budgets_window_and_no_future(self):
        for k, slots in s.DEFAULT_SLOTS.items():
            settings = s.Settings(slots, window=40)
            records = history(range(0, 60, 2))
            for arm in ("T1", "T2", "T3"):
                row = s.select_history(arm, 60, records, settings)
                steps = row["history_steps"]
                self.assertEqual(len(steps), k)
                self.assertEqual(steps, sorted(set(steps)))
                self.assertTrue(all(21 <= i < 60 and i % 2 == 0 for i in steps))
                self.assertTrue(row["selection_triggered"])
                self.assertEqual(steps[-1], 58)
                if arm != "T1":
                    self.assertEqual(row["event_slots_filled"], slots[1])
                with self.assertRaises(ValueError):
                    s.select_history(arm, 58, records, settings)

    def test_cold_and_exact_budget_no_pruning(self):
        for n in range(6):
            for arm in ("T1", "T2", "T3"):
                row = s.select_history(arm, n, history(range(n)), s.Settings())
                self.assertEqual(row["history_steps"], list(range(n)))
                self.assertFalse(row["selection_triggered"])
                self.assertEqual(row["budget_full"], n == 5)

    def test_shared_coverage_gap_and_reproducible_ties(self):
        records = history(range(12))
        for r in records:
            r["turn_amount"] = 0
            r["target_score"] = {2: 1, 3: 0.9, 8: 0.7}.get(r["env_step"], 0)
        settings = s.Settings()
        a, b = [s.select_history(arm, 12, records, settings) for arm in ("T2", "T3")]
        self.assertEqual(b["event_steps"], [2, 8])
        for row in (a, b):
            self.assertEqual(set(row["history_steps"]) - set(row["event_steps"]), {0, 5, 11})
        self.assertEqual(s.select_history("T2", 12, records, settings), a)
        relaxed = s.select_history("T3", 12, records, s.Settings(gap=20))
        self.assertEqual(relaxed["event_steps"], [2, 3])
        self.assertEqual(relaxed["event_fallback_count"], 1)

    def test_all_context_keeps_events_on_planning_frames(self):
        records = history([0, 3])
        for arm in ("T2", "T3"):
            row = s.select_history(arm, 12, records, s.Settings(source="all"))
            self.assertEqual(row["event_steps"], [3])
            self.assertEqual(row["event_fallback_count"], 1)
            self.assertEqual(len(row["history_steps"]), 5)
            self.assertIn(11, row["history_steps"])

    def test_shadow_comparisons_share_prefix(self):
        settings = s.Settings()
        records = history(range(13))
        row = s.select_history("T3", 13, records, settings)
        audit = s.shadow_choices(row, records, settings)
        t1 = set(s.select_history("T1", 13, records, settings)["history_steps"])
        t2 = set(s.select_history("T2", 13, records, settings)["event_steps"])
        self.assertEqual(audit["overlap_t3_t1"], len(t1.intersection(row["history_steps"])) / 5)
        self.assertEqual(audit["event_overlap_t3_t1"], len(t1.intersection(row["event_steps"])) / 2)
        self.assertEqual(audit["event_overlap_t3_t2"], len(t2.intersection(row["event_steps"])) / 2)
        self.assertGreaterEqual(audit["overlap_t3_t2"], 0.6)
        empty = s.select_history("T3", 0, [], settings)
        self.assertIsNone(s.shadow_choices(empty, [], settings)["overlap_t3_t1"])
