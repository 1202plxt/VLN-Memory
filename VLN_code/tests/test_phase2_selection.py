"""CPU checks for the historical-frame ERP budget and frozen head panel."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts/research"), *sys.path]):
    from phase2_selection import parse_heads, select_tokens


class SelectionTests(unittest.TestCase):
    def selected(self, arm, scores=None, step=0, seed=42):
        ids = select_tokens(arm, scores, ("s", "1"), step, seed)
        self.assertEqual(ids.shape, (70,))
        self.assertEqual(ids.dtype, np.int64)
        self.assertTrue(np.all(np.diff(ids) > 0))
        self.assertTrue(0 <= ids[0] and ids[-1] < 360)
        grid = np.zeros(360, dtype=bool)
        grid[ids] = True
        return grid.reshape(12, 30)

    def test_peak_at_seam_selects_full_height_and_stratified_complement(self):
        scores = np.zeros((12, 30))
        scores[-1, [28, 29, 0, 1]] = 2
        scores[0, 13] = 7  # Strongest single cell, weaker four-column window.
        grid = self.selected("B2_target_slice", scores.ravel())
        self.assertTrue(grid[:, [28, 29, 0, 1]].all())
        for band in np.split(grid[:, 2:28], 2):
            self.assertEqual([cell.sum() for cell in np.array_split(band, 11, axis=1)], [1] * 11)

    def test_random_slice_is_stable_and_uses_identical_skeleton(self):
        first = self.selected("B1_random_slice")
        changed = self.selected("B1_random_slice", step=1)
        self.assertFalse(np.array_equal(first, changed))
        self.assertFalse(np.array_equal(first, self.selected("B1_random_slice", seed=43)))
        np.testing.assert_array_equal(first, self.selected("B1_random_slice", np.arange(360)))
        scores = np.zeros((12, 30))
        scores[:, 5:9] = 1
        np.testing.assert_array_equal(first, self.selected("B2_target_slice", scores.ravel()))

    def test_topk_keeps_all_peaks_when_several_strata_are_full(self):
        scores = np.zeros((12, 30))
        scores[6:, :8] = 1
        grid = self.selected("B3_target_2d_topk", scores.ravel())
        self.assertTrue(grid[6:, :8].all())
        for band in np.split(grid, 2):
            self.assertTrue(all(cell.any() for cell in np.array_split(band, 11, axis=1)))

    def test_ties_and_invalid_inputs(self):
        scores = np.ones(360)
        self.assertTrue(self.selected("B3_target_2d_topk", scores).ravel()[:48].all())
        self.assertTrue(self.selected("B2_target_slice", scores)[:, :4].all())
        for arm in ("B2_target_slice", "B3_target_2d_topk"):
            for invalid in (None, np.ones(359), np.ones((12, 30)), -scores, scores * np.nan, scores * np.inf):
                with self.subTest(arm=arm), self.assertRaises(ValueError):
                    self.selected(arm, invalid)
        with self.assertRaises(ValueError):
            self.selected("B0", scores)

    def test_zero_based_head_panel(self):
        heads = parse_heads("tier10")
        self.assertEqual(len(set(heads)), 10)
        self.assertEqual(parse_heads("L23"), ((23, 7), (23, 6), (23, 11), (23, 14)))
        self.assertEqual(set().union(*(parse_heads(layer) for layer in ("L19", "L23", "L27"))), set(heads))
        self.assertEqual(parse_heads("L19H10, L23H7, L27H15"), heads[:3])
        self.assertEqual(parse_heads("L3H0,L31H15"), ((3, 0), (31, 15)))
        for bad in ("", "L4H1", "L19H16", "L19H1,L19H01", "L23H7,", "L23H-1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_heads(bad)
