"""Offline CPU generation with an actual tiny PanoVLN/Qwen3.5 and synthetic RGB.

Uses the repository's small configurable PanoVGGT aggregator with a conv
patch stem, so neither model needs a download, weights or Habitat.
"""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT / "scripts/research"), *sys.path]):
    import phase2_memory as memory
    from phase2_selection import parse_heads

HAS_MODEL = all(importlib.util.find_spec(name) for name in ("torch", "transformers"))
KEY = ("test", "91")
HEADS = parse_heads("tier10")


class TemporalTests(unittest.TestCase):
    def test_missing_reordered_and_future_frames_rejected(self):
        model = SimpleNamespace(generate=None)
        agent = SimpleNamespace(
            model=model,
            memory_pool_window_frames=100,
            max_memory_images=10,
            rgb_history=[],
            _select_image_indices=lambda: [],
        )
        policy = memory.MemoryPolicy(None, agent, "B2_target_slice", KEY, HEADS, 42)
        policy.steps = 2
        for invalid in ([0, 2, 1], [1, 1, 2], [0, 3], [3, 2], [-1, 2]):
            with self.subTest(indices=invalid), self.assertRaises(ValueError):
                policy._history(invalid)
        with self.assertRaisesRegex(RuntimeError, "Missing"):
            policy._history([0, 2])
        with self.assertRaisesRegex(RuntimeError, "fresh episode"), policy:
            self.fail("reused a policy across episodes")

    def test_replan_index_selection_window_and_uniform_cap(self):
        self.assertEqual(memory.select_replan_indices([], 0, 10, 100), [0])
        self.assertEqual(memory.select_replan_indices([0, 5, 11], 16, 10, 100), [0, 5, 11, 16])
        # Sliding window is counted in env steps: window=10 at step 15 keeps >= 6.
        self.assertEqual(memory.select_replan_indices([0, 5, 6, 11], 15, 10, 10), [6, 11, 15])
        # Uniform cap keeps oldest and newest in-window replans with no duplicates.
        pool = list(range(0, 40, 2))  # 20 past replan steps
        picked = memory.select_replan_indices(pool, 45, 10, 100)
        self.assertEqual(len(picked), 11)
        self.assertEqual(picked[0], 0)
        self.assertEqual(picked[-2], 38)
        self.assertEqual(picked[-1], 45)
        self.assertEqual(picked, sorted(set(picked)))
        self.assertEqual(memory.select_replan_indices(pool, 45, 1, 100), [38, 45])
        self.assertEqual(memory.select_replan_indices(pool, 45, 0, 100), [45])

    def test_replan_selector_hook_restores_and_respects_b0_flag(self):
        native_selector = lambda: [0]
        agent = SimpleNamespace(
            model=SimpleNamespace(generate=lambda **kw: kw),
            memory_pool_window_frames=100,
            max_memory_images=10,
            rgb_history=[],
            _select_image_indices=native_selector,
        )
        with memory.MemoryPolicy(None, agent, "B0_native", KEY, HEADS, 42, history_source="replan"):
            self.assertIs(agent._select_image_indices, native_selector)
        with memory.MemoryPolicy(
            None, agent, "B0_native", KEY, HEADS, 42, history_source="replan", b0_replan_history=True
        ):
            self.assertIsNot(agent._select_image_indices, native_selector)
        self.assertIs(agent._select_image_indices, native_selector)
        with memory.MemoryPolicy(None, agent, "B2_target_slice", KEY, HEADS, 42, history_source="replan"):
            self.assertIsNot(agent._select_image_indices, native_selector)
        self.assertIs(agent._select_image_indices, native_selector)


@unittest.skipUnless(HAS_MODEL, "Tiny CPU model requires torch and transformers with Qwen3.5")
class TinyModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global torch
        import torch

        root = ROOT / "src/panovln"
        with patch.object(sys, "path", [str(root), str(root / "src"), *sys.path]):
            from src.qwen_vl import Qwen3_5Config
            from src.qwen_vl import modeling_qwen3_5 as pano

            # The optional DINO downloader imports requests even for the offline conv stem.
            with patch.dict(sys.modules, {"requests": SimpleNamespace()}):
                from panovggt.models.panovggt_model import PanoVGGTModel

        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(9)
        cfg = Qwen3_5Config(
            text_config=dict(
                num_hidden_layers=32,
                hidden_size=64,
                intermediate_size=96,
                num_attention_heads=16,
                num_key_value_heads=4,
                head_dim=16,
                vocab_size=64,
                linear_key_head_dim=16,
                linear_value_head_dim=16,
                linear_num_key_heads=2,
                linear_num_value_heads=2,
                pad_token_id=0,
                rope_parameters=dict(
                    rope_type="default",
                    rope_theta=10000.0,
                    partial_rotary_factor=1.0,
                    mrope_section=[3, 3, 2],
                ),
            ),
            vision_config=dict(
                depth=1,
                num_heads=2,
                hidden_size=32,
                out_hidden_size=64,
                intermediate_size=48,
                patch_size=2,
                temporal_patch_size=1,
                num_position_embeddings=64,
            ),
            image_token_id=10,
            video_token_id=11,
            vision_start_token_id=12,
            vision_end_token_id=13,
            panovggt_enabled=True,
            attn_implementation="sdpa",
        )

        with patch.multiple(pano, PANOVGGT_AGGREGATOR_CONTEXT_DIM=32, PANOVGGT_MLP_HIDDEN_SIZE=16):
            cls.model = pano.Qwen3_5ForConditionalGenerationForPanoVLN(cfg)
        cls.model.panovggt = PanoVGGTModel(
            img_size=8,
            patch_size=2,
            embed_dim=16,
            aggregator=dict(depth=2, num_heads=2, patch_embed="conv", pos_mlp_hidden=16),
            enable_camera=False,
            enable_depth=False,
            enable_point=False,
            enable_global_points=False,
        )
        cls.model._panovggt_weights_ready = True
        cls.model.eval().requires_grad_(False)

    @staticmethod
    def prompt(n, value=1.0, dense=False):
        # The same raw current image is 24 x 60 before merging and 12 x 30 after.
        lengths = [360 if dense else 70] * n + [360]
        ids = [1, 2]
        for size in lengths:
            ids.extend([12] + [10] * size + [13])
        ids = torch.tensor([ids + [3]])
        return dict(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            mm_token_type_ids=(ids == 10).int(),
            image_num_images=torch.tensor([n + 1]),
            image_current_index=torch.tensor([n]),
            image_grid_thw=torch.tensor([[1, 24, 60] if size == 360 else [1, 10, 28] for size in lengths]),
            pixel_values=torch.full((sum(lengths) * 4, 12), float(value)),
            image_erp_geometry=torch.tensor([[2.6, 0.1]] * (n + 1)),
            panovggt_pixel_values=torch.full((1, 3, 8, 16), float(value)),
        )

    def generate(self, x):
        return self.model.generate(
            **x,
            do_sample=False,
            disable_compile=True,
            use_cache=True,
            min_new_tokens=3,
            max_new_tokens=3,
            output_logits=True,
            return_dict_in_generate=True,
        )

    def test_fused_current_sparse_vision_and_dense_reference_positions(self):
        model, inner = self.model, self.model.model
        x = self.prompt(0)
        baseline = self.generate(x)
        deltas = []
        hook = model.panovggt_mlp.register_forward_hook(lambda m, a, o: deltas.append(o[0].clone()))
        try:
            with memory.sparse_prefill(model, x, [], HEADS) as cold:
                result = self.generate(x)
        finally:
            hook.remove()
        self.assertEqual(len(deltas), 1)
        self.assertGreater(deltas[0].abs().max().item(), 0)
        (base,) = inner._pano_origin_get_image_features(
            x["pixel_values"], x["image_grid_thw"], return_dict=True
        ).pooler_output
        torch.testing.assert_close(cold["features"], base + deltas[0])
        self.assertEqual(cold["features"].shape, (360, 64))
        self.assertAlmostEqual(cold["scores"].sum(), 1, places=5)
        for a, b in zip(baseline.logits, result.logits):
            torch.testing.assert_close(a, b, atol=0, rtol=0)

        frames = [
            memory.Frame(i, cold["features"] + i, cold["scores"]).compress(arm, KEY, 42)
            for i, arm in enumerate(("B2_target_slice", "B3_target_2d_topk"))
        ]
        prompt = self.prompt(2)
        # Poison placeholder pixels to expose any accidental history ViT use.
        prompt["pixel_values"][:-1440] = torch.nan
        positions, grids, embeddings = [], [], []

        def trace(module, args, kw):
            positions.append(kw["position_ids"].clone())
            embeddings.append(kw["inputs_embeds"].clone())

        trace_hook = inner.language_model.register_forward_pre_hook(trace, with_kwargs=True)
        vision_hook = inner.visual.register_forward_pre_hook(
            lambda m, a, kw: grids.append(kw["grid_thw"].tolist()), with_kwargs=True
        )
        try:
            with memory.sparse_prefill(model, prompt, frames, HEADS) as warm:
                result = self.generate(prompt)
        finally:
            trace_hook.remove()
            vision_hook.remove()
        self.assertEqual(grids, [[[1, 24, 60]]])
        self.assertEqual(len(positions), 3)
        self.assertTrue(all(torch.isfinite(logits).all() for logits in result.logits))
        torch.testing.assert_close(warm["features"], cold["features"])
        expected_embeddings = torch.cat([frames[0].features, frames[1].features, cold["features"]])
        actual = embeddings[0][prompt["input_ids"] == 10]
        self.assertEqual(actual.shape, (500, 64))
        torch.testing.assert_close(actual, expected_embeddings)

        # Independent reference: let Qwen build an uncompressed all-HD prompt
        # and remove history entries ONLY after calculating the native mRoPE.
        dense = self.prompt(2, dense=True)
        pos, delta = inner.get_rope_index(**dense)
        keep = torch.ones(dense["input_ids"].size(1), dtype=torch.bool)
        for i, frame in enumerate(frames):
            offset = 3 + i * 362
            keep[offset : offset + 360] = False
            keep[frame.ids + offset] = True
        n = prompt["input_ids"].size(1)
        self.assertEqual(positions[0].shape, (4, 1, n))
        torch.testing.assert_close(positions[0][0, 0], torch.arange(n))
        torch.testing.assert_close(positions[0][1:], pos[:, :, keep])
        torch.testing.assert_close(inner.rope_deltas, delta + 2 * (360 - 70))
        for i in (1, 2):
            torch.testing.assert_close(positions[i], positions[0][..., -1:] + i)

    def test_queued_observation_causality_and_episode_isolation(self):
        model = self.model
        make = self.prompt

        class Agent:
            device = "cpu"
            memory_pool_window_frames = 3

            def __init__(self):
                self.model = model
                self.rgb_history = []
                self.model_generated_actions = []

            def _select_image_indices(self):
                return list(range(len(self.rgb_history)))[-3:]

            def _prepare_selected_images(self, indices):
                return [self.rgb_history[i] for i in indices]

            def act(self, obs, info, eid):
                self.rgb_history.append(obs["rgb"])
                if len(self.rgb_history) in (1, 3):
                    count = len(self._select_image_indices()) - 1
                    out = model.generate(**make(count, obs["rgb"]), max_new_tokens=2)
                    self.model_generated_actions.append(out)
                return {"action": 1}

        def auxiliary(native, agent, text, images, rgb):
            self.assertEqual(images[-1], rgb)
            self.assertEqual(text, "go")
            return make(len(images) - 1, rgb)

        def run(future, arm, history_source="all"):
            agent = Agent()
            with (
                patch.object(memory, "pack", side_effect=auxiliary),
                memory.MemoryPolicy(
                    None, agent, arm, KEY, HEADS, 42, history_source=history_source
                ) as policy,
            ):
                for i, value in enumerate([1.0, 2.0, future]):
                    obs = {"rgb": value, "instruction": {"text": "go"}}
                    self.assertEqual(policy.act(obs, {}, 91), {"action": 1})
                    if history_source == "all" and i == 1:
                        # A non-decision frame has been read before the next RGB exists.
                        past = policy.cache[1]
                        self.assertEqual(past.features.shape, (360, 64))
                if history_source == "all":
                    retained = policy.cache[1]
                    self.assertIn(2, policy.cache)
                    self.assertNotIn(0, policy.cache)
                    self.assertEqual(retained.features.shape, (70, 64))
                    torch.testing.assert_close(retained.features, past.features[retained.ids])
                    self.assertEqual(
                        policy.audit(),
                        dict(replans=2, auxiliary_prefills=1, history_slots=2, history_tokens=140),
                    )
                else:
                    self.assertIn(2, policy.cache)
                    self.assertNotIn(1, policy.cache)
                    self.assertNotIn(0, policy.cache)
                    self.assertEqual(
                        policy.audit(),
                        dict(replans=2, auxiliary_prefills=0, history_slots=1, history_tokens=70),
                    )
                    retained, past = policy.cache[2], policy.cache[2]
            self.assertFalse(policy.cache)
            return retained, past.scores

        a, score_a = run(3.0, "B2_target_slice", "all")
        b, score_b = run(99.0, "B2_target_slice", "all")
        torch.testing.assert_close(a.features, b.features)
        torch.testing.assert_close(a.ids, b.ids)
        np.testing.assert_array_equal(score_a, score_b)
        for arm in ("B1_random_slice", "B2_target_slice", "B3_target_2d_topk"):
            run(4.0, arm, "replan")
        for arm in ("B1_random_slice", "B3_target_2d_topk"):
            run(4.0, arm, "all")

    def test_maximum_window_and_single_head_readout(self):
        from a14_instruction_counterfactual_probe import capture

        # Verify the CLI subset reads the exact decision query used by A14.
        x = self.prompt(0)
        oracle = capture(self.model, x)
        with memory.sparse_prefill(self.model, x, [], parse_heads("L19H10")) as state:
            self.generate(x)
        np.testing.assert_allclose(state["scores"], oracle[4 * 16 + 10], atol=1e-6)
        frames = [
            memory.Frame(i, state["features"], state["scores"]).compress("B1_random_slice", KEY, 42)
            for i in range(10)
        ]
        full = self.prompt(10)
        self.assertEqual(int((full["input_ids"] == 10).sum()), 1060)
        with memory.sparse_prefill(self.model, full, frames, HEADS):
            output = self.generate(full)
        self.assertTrue(all(torch.isfinite(x).all() for x in output.logits))

    def test_hooks_unwind_on_failure(self):
        inner = self.model.model
        original = inner.get_image_features, inner.get_rope_index, inner.language_model.forward
        op = torch.nn.functional.scaled_dot_product_attention
        x = self.prompt(0)
        with self.assertRaisesRegex(RuntimeError, "abort"), memory.sparse_prefill(self.model, x, [], HEADS):
            with patch.object(
                inner.language_model.layers[19].self_attn, "forward", side_effect=RuntimeError("abort")
            ):
                self.generate(x)
        self.assertEqual(
            original, (inner.get_image_features, inner.get_rope_index, inner.language_model.forward)
        )
        self.assertIs(op, torch.nn.functional.scaled_dot_product_attention)
        self.assertIsNone(self.model._pano_runtime_grid_thw)
