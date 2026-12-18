"""CPU contract checks without Habitat, torch, checkpoints or real trajectories."""

import csv
import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts/research"), *sys.path]):
    import a14_cf_metrics as metrics
    import a14_instruction_counterfactual_probe as probe


def row(**kwargs):
    return dict(
        {
            "scene_id": "s",
            "episode_id": "1",
            "state_id": "sample",
            "history_images": 1,
            "position": [0, 0, 0],
            "rotation_wxyz": [1, 0, 0, 0],
            "reference_path": [[0, 0, 0], [0, 0, -4]],
        },
        **kwargs,
    )


class GeometryTests(unittest.TestCase):
    def test_grid_wrap_and_heading(self):
        np.testing.assert_array_equal(metrics.ANGLES.reshape(12, 30)[0], np.arange(-174, 180, 12))
        left = metrics.sector(180).reshape(12, 30)
        self.assertEqual(np.flatnonzero(left[0]).tolist(), [0, 1, 28, 29])
        self.assertTrue((left == left[0]).all())
        right = metrics.geometry(row(reference_path=[[0, 0, 0], [5, 0, 0]]))
        np.testing.assert_allclose(right.bearings, 90)
        self.assertEqual(right.slices, ("warm_turn",))
        rotated = metrics.geometry(row(rotation_wxyz=[1, 0, -1, 0]))
        np.testing.assert_allclose(rotated.bearings, -90)
        self.assertEqual(metrics.geometry(row(history_images=0)).slices, ("cold",))

    def test_arc_union_uses_interior_bearings(self):
        sample = metrics.geometry(row(reference_path=[[0, 0, 0], [0, 0, -1], [4, 0, -1]]))
        self.assertEqual(sample.slices, ("warm_front", "turn_upcoming"))
        np.testing.assert_allclose(sample.bearings, [0, np.degrees(np.arctan(0.5)), 45])
        np.testing.assert_array_equal(
            sample.masks[3],
            metrics.sector(np.degrees(np.arctan(np.maximum(np.linspace(0.85, 2, 12) - 1, 0)))),
        )
        self.assertEqual(sample.masks.shape, (4, 360))

    def test_exclusions(self):
        cases = [
            ("elevation", row(position=[0, 0.36, 0])),
            ("off_route", row(position=[0.66, 0, 0])),
            ("near_end", row(position=[0, 0, -1.6])),
            ("ambiguous", row(reference_path=[[0, 0, 0], [0, 0, -3], [0, 0, 0], [3, 0, 0]])),
        ]
        for reason, data in cases:
            with self.subTest(reason), self.assertRaisesRegex(metrics.Excluded, reason):
                metrics.geometry(data)
        self.assertEqual(metrics.geometry(row(position=[0.65, 0, 0])).gap, 0.65)

    def test_stratification(self):
        paths = [
            {"history_images": 0},
            {},
            {"reference_path": [[0, 0, 0], [5, 0, 0]]},
            {"reference_path": [[0, 0, 0], [0, 0, -1], [4, 0, -1]]},
        ]
        states = [metrics.geometry(row(state_id=str(i), **paths[i % 4])) for i in range(200)]
        chosen = metrics.stratify(states, 160, 42)
        ids = [s.row["state_id"] for s in chosen]
        self.assertEqual(ids, [s.row["state_id"] for s in metrics.stratify(states[::-1], 160, 42)])
        self.assertEqual(len(set(ids)), 160)
        self.assertEqual([sum(s.slices[-1] == g for s in chosen) for g in metrics.SLICES], [40] * 4)
        self.assertEqual(sum("warm_front" in s.slices for s in chosen), 80)
        self.assertEqual(len(metrics.stratify(states[::4], 160, 42)), 50)


class StatisticsTests(unittest.TestCase):
    def test_metrics(self):
        masks = metrics.geometry(row()).masks
        a, b = np.zeros((2, 128, 360))
        a[:, 14], b[:, 0] = 1, 1
        out = metrics.measurements(a, b, masks)
        self.assertEqual(out.shape, (4, 128, 9))
        np.testing.assert_allclose(out[0, 0], [1, 0, 1, 1, 0, 1, 1, 7.5, 0])
        np.testing.assert_allclose(metrics.measurements(b, a, masks)[0, 0], [0, 1, -1, 0, 1, -1, 1, 0, 7.5])
        uniform = np.full_like(a, 1 / 360)
        np.testing.assert_allclose(metrics.measurements(uniform, uniform, masks)[0, 0, 6:], [0, 1, 1])
        with self.assertRaises(ValueError):
            metrics.measurements(a, b * 0, masks)

    def test_paired_episode_means_and_intervals(self):
        rec = []
        for scene, val in [("a", 0.1), ("a", 0.3), ("b", 0.8)]:
            matrix = np.zeros((4, 128, 9))
            matrix[:, :, 0] = val + 0.1
            matrix[:, :, 1] = val
            matrix[:, :, 2] = 0.1
            rec.append((metrics.geometry(row(scene_id=scene)), matrix))
        self.assertEqual(metrics.DRAWS, 5000)
        # One slice suffices to check resampling. The delta is constant in each pair.
        result = next(metrics.aggregate(rec, 42))
        self.assertEqual((result["states"], result["episodes"]), (3, 2))
        self.assertAlmostEqual(result["mass_orig"], 0.6)
        self.assertAlmostEqual(result["mass_cf"], 0.5)
        self.assertAlmostEqual(result["delta_inst_lo"], 0.1)
        self.assertAlmostEqual(result["delta_inst_hi"], 0.1)
        self.assertAlmostEqual(result["mass_orig_lo"], 0.3)
        self.assertAlmostEqual(result["mass_orig_hi"], 0.9)

    def test_ranking_requires_both(self):
        table = [
            {
                "layer": 3,
                "head": i,
                "slice": g,
                "horizon": metrics.HORIZONS[-1],
                "delta_inst": value,
                "lift_orig": lift,
            }
            for i, (front, turn, lift) in enumerate([(0.9, -0.1, 2), (0.2, 0.3, 2), (0.6, 0.6, 0.8)])
            for g, value in [("warm_front", front), ("warm_turn", turn)]
        ]
        ranking = metrics.rank_heads(table)
        self.assertEqual(ranking[0]["head"], 1)
        self.assertEqual(ranking[0]["score"], 0.2)
        self.assertFalse(ranking[1]["both_positive_aligned"])
        self.assertEqual(metrics.rank_heads(table[::2]), [])


class InputTests(unittest.TestCase):
    def test_dataset_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "train_guide.json.gz"
            with gzip.open(dataset, "wt") as f:
                json.dump(
                    {
                        "episodes": [
                            {
                                "scene_id": f"mp3d/{s}/{s}.glb",
                                "episode_id": i,
                                "instruction": {"instruction_text": text},
                            }
                            for i, s, text in [(1, "s", "go"), (2, "t", "turn"), (3, "u", "go")]
                        ]
                    },
                    f,
                )
            eps = probe.load_episodes(dataset)
            k = ("s", "1")
            self.assertEqual(probe.select_donors(eps, [k], "random_mismatch", 42)[k], ("t", "2"))
            self.assertIsNone(probe.select_donors(eps, [k], "empty", 42)[k])
            with self.assertRaises(ValueError):
                probe.select_donors({k: eps[k]}, [k], "random_mismatch", 42)
            ready = Path(tmp) / "ready.jsonl"
            ready.write_text(json.dumps(row()) + "\n" + json.dumps(row(state_id="b", position=[9, 0, 0])))
            states, dropped = probe.select_states(ready, eps, 160, 42)
            self.assertEqual((len(states), dropped["off_route"]), (1, 1))
            ready.write_text((json.dumps(row()) + "\n") * 2)
            with self.assertRaisesRegex(ValueError, "Duplicate state"):
                probe.select_states(ready, eps, 160, 42)

    def test_frame_order_and_missing_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for i in [1, 2]:
                Image.new("RGB", (4, 2), (i, 0, 0)).save(base / f"{i}.png")
            state = metrics.geometry(row(image_paths=["1.png", "2.png"]))
            frames = probe.archived_frames(state, base)
            self.assertEqual([im.getpixel((0, 0))[0] for im in frames], [1, 2])
            state.row["image_paths"].pop()
            with self.assertRaises(ValueError):
                probe.archived_frames(state, base)

    def test_replay_and_pose_guard(self):
        pose = SimpleNamespace(position=np.zeros(3), rotation=SimpleNamespace(real=-1, imag=[0, 0, 0]))
        ep = SimpleNamespace(scene_id="s", episode_id=1)
        native = SimpleNamespace(select_vln_eval_image_indices=lambda n, *_: list(range(n)))
        agent = SimpleNamespace(reset=lambda: None, max_memory_images=10, memory_pool_window_frames=100)
        env = SimpleNamespace(
            reset=lambda: {"rgb": np.zeros((2, 4, 3))},
            episode_over=False,
            step=lambda action: {"rgb": np.full((2, 4, 3), action["action"])},
            sim=SimpleNamespace(get_agent_state=lambda: pose),
        )
        states = [metrics.geometry(row(step=1))]
        _, images = next(probe.replay_episode(native, env, agent, ep, states, [2]))
        self.assertEqual([im.getpixel((0, 0))[0] for im in images], [0, 2])
        pose.position[0] = 0.1
        with self.assertRaisesRegex(ValueError, "diverged"):
            next(probe.replay_episode(native, env, agent, ep, states, [2]))

    def test_paired_output_contract(self):
        states = [
            metrics.geometry(row(state_id="a", history_images=0)),
            metrics.geometry(row(state_id="b", reference_path=[[0, 0, 0], [0, 0, -1], [4, 0, -1]])),
            metrics.geometry(row(state_id="c", reference_path=[[0, 0, 0], [5, 0, 0]])),
        ]
        frames = ((s, [None] * (1 + s.row["history_images"]), "images") for s in states)
        uniform = np.full((128, 360), 1 / 360)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(probe, "frame_sequences", return_value=frames),
            patch.object(probe, "compare", return_value=((uniform, uniform), (400, 402))) as compare,
            patch("builtins.print"),
        ):
            args = SimpleNamespace(out=Path(tmp), seed=42)
            k, j = ("s", "1"), ("z", "2")
            probe.probe(args, None, None, {k: ("go", None), j: ("right", None)}, states, {k: j})
            self.assertEqual(compare.call_count, 3)
            self.assertEqual(compare.call_args.args[-2:], ("go", "right"))
            for name, count in [("details", 3 * 4 * 128), ("summary", 5 * 4 * 128), ("ranking", 128)]:
                with (args.out / f"{name}.csv").open(encoding="utf-8") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), count)
                if name == "summary":
                    self.assertEqual({r["slice"] for r in rows}, {"all", *metrics.SLICES})
                    self.assertTrue(all(float(r["delta_inst"]) == 0 for r in rows))

    def test_fresh_output_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            with probe.output_lock(out):
                self.assertTrue(out.is_dir())
            with self.assertRaises(FileExistsError), probe.output_lock(out):
                self.fail("must not overwrite")


class HookTests(unittest.TestCase):
    def test_transient_hooks_and_cleanup(self):
        original = lambda *args: "unchanged"
        ops = SimpleNamespace(scaled_dot_product_attention=original)
        forward = lambda: ops.scaled_dot_product_attention(None, None, None)
        layers = [SimpleNamespace(self_attn=SimpleNamespace(forward=forward)) for _ in range(32)]
        model = SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(layers=layers)))
        with patch.object(probe, "last_query", return_value="row"):
            with probe.observe_sdpa(model, ops, None) as hits:
                for i in metrics.LAYERS:
                    self.assertEqual(layers[i].self_attn.forward(), "unchanged")
                self.assertEqual(set(hits), set(metrics.LAYERS))
            with self.assertRaisesRegex(RuntimeError, "Incomplete"), probe.observe_sdpa(model, ops, None):
                pass
            with self.assertRaisesRegex(RuntimeError, "Multiple"), probe.observe_sdpa(model, ops, None):
                layers[3].self_attn.forward()
                layers[3].self_attn.forward()
        self.assertIs(ops.scaled_dot_product_attention, original)
        self.assertTrue(all(layer.self_attn.forward is forward for layer in layers))
