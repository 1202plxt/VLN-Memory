"""Prompt placement, motion conventions and causal telemetry."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(
    sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts/research"), *sys.path]
):
    from phase22_progress_prompt import MODES, insert_metadata, metadata


def messages(n):
    image = {"type": "image"}
    return [
        {"role": "system", "content": [{"type": "text", "text": "unchanged"}]},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "instruction"},
                *([image] * n),
                {"type": "text", "text": "\nCurrent observation (panoramic view):"},
                image,
                {"type": "text", "text": "\nDevise the next action sequence."},
            ],
        },
    ]


class PromptTests(unittest.TestCase):
    def test_identity_cold_and_native(self):
        for mode in MODES:
            m = messages(0)
            self.assertIs(insert_metadata(m, 0, metadata(mode, [], 0, [], 15)), m)
        warm = messages(1)
        self.assertIs(insert_metadata(warm, 1, metadata("native", [0], 1, [1], 15)), warm)

    def test_time_and_placebo(self):
        def render(mode, steps):
            return metadata(mode, steps, 60, [1] * 60, 15)

        steps = [12, 25, 39, 42, 55]
        time = render("time", steps)
        self.assertIn("[48, 35, 21, 18, 5]", time)
        self.assertEqual(
            time.replace("[48, 35, 21, 18, 5]", "[48, 37, 26, 16, 5]"),
            render("uniform_time", steps),
        )
        for steps in ([3], [1, 3], [2, 4, 6]):
            self.assertEqual(render("time", steps), render("uniform_time", steps))

    def test_motion_uses_intervals_from_selected_frames(self):
        text = metadata("motion", [0, 2, 5], 6, [2, 1, 1, 2, 3, 1], 15)
        self.assertIn("[6, 4, 1]", text)
        self.assertIn("Forward actions since each view: [3, 2, 1]", text)
        self.assertIn("[+15, +0, +0]", text)
        self.assertIn("[-30]", metadata("motion", [0], 2, [3, 3], 15))

    def test_only_insert_after_contiguous_history(self):
        orig = messages(3)
        for mode in MODES[1:]:
            text = metadata(mode, [0, 1, 4], 5, [1] * 5, 15)
            new = insert_metadata(orig, 3, text)
            self.assertIs(new[0], orig[0])
            content = new[1]["content"]
            self.assertEqual(content[4], {"type": "text", "text": text})
            self.assertEqual(content[:4] + content[5:], orig[1]["content"])
        self.assertEqual(orig, messages(3))
        with self.assertRaises(ValueError):
            insert_metadata(orig, 2, text)
        orig[-1]["content"].insert(2, {"type": "text", "text": "gap"})
        with self.assertRaises(ValueError):
            insert_metadata(orig, 3, text)

    def test_reject_future_incomplete_or_terminal_prefix(self):
        for steps, actions in (
            ([2], [1, 1]),
            ([1, 0], [1, 1]),
            ([0, 0], [1, 1]),
            ([0], [1, 1, 2]),
            ([-1], [1, 1]),
            ([0], [1]),
            ([0], [0, 1]),
        ):
            with self.assertRaises(ValueError):
                metadata("time", steps, 2, actions, 15)
