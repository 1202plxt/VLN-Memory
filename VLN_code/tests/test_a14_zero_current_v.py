"""Numerical and lifecycle checks for the closed-loop ablation without torch."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts/research"), *sys.path]):
    import a14_zero_current_v as intervention

SPAN = (3, 363, 365)


def sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    """NumPy reference for scalar query, key and value dimensions."""
    if enable_gqa:
        k, v = (np.repeat(x, q.shape[1] // k.shape[1], axis=1) for x in (k, v))
    logits = (q @ k.swapaxes(-2, -1)) * (1 if scale is None else scale)
    if is_causal:
        attn_mask = np.tri(*logits.shape[-2:], dtype=bool)
    if attn_mask is not None:
        logits = np.where(attn_mask, logits, -np.inf) if attn_mask.dtype == bool else logits + attn_mask
    weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return (weights / weights.sum(axis=-1, keepdims=True)) @ v


def tensors(q_len, k_len, kv=4):
    q = np.zeros((1, 16, q_len, 1))
    k = np.zeros((1, kv, k_len, 1))
    v = np.broadcast_to(np.arange(1.0, kv + 1)[None, :, None, None], k.shape).copy()
    return q, k, v


class ValueTests(unittest.TestCase):
    def test_causal_prefill_and_cached_decode(self):
        start, end, prompt = SPAN
        for decode in (False, True):
            q, k, v = tensors(1 if decode else prompt, prompt + int(decode))
            before = v.copy()
            opts = {"enable_gqa": True, "is_causal": not decode}
            native = sdpa(q, k, v, **opts)
            out = intervention.zero_current_v(sdpa, SPAN, [6, 7, 10], q, k, v, **opts)
            np.testing.assert_array_equal(v, before)
            np.testing.assert_array_equal(out[:, [4, 5, 11]], native[:, [4, 5, 11]])
            if not decode:
                np.testing.assert_array_equal(out[:, :, :start], native[:, :, :start])
            # Uniform softmax still divides by ALL visible keys, including the zeroed ones.
            visible = np.array([prompt + 1]) if decode else np.arange(1, prompt + 1)
            fraction = 1 - np.clip(visible - start, 0, end - start) / visible
            for head, value in [(6, 2), (7, 2), (10, 3)]:
                np.testing.assert_allclose(out[0, head, :, 0], value * fraction)

    def test_per_head_mask_and_scale_with_expanded_kv(self):
        q, k, v = tensors(1, SPAN[2] + 1, kv=16)
        q.fill(1)
        k[:, :, SPAN[0]] = 2
        mask = np.full((1, 16, 1, k.shape[2]), -np.inf)
        mask[..., 0] = 0
        mask[:, 10, :, SPAN[0]] = 1
        out = intervention.zero_current_v(sdpa, SPAN, [10, 6], q, k, v, attn_mask=mask, scale=0.25)
        self.assertAlmostEqual(out[0, 10, 0, 0], 11 / (1 + np.exp(1.5)))
        self.assertEqual(out[0, 6, 0, 0], 7)

    def test_rejects_wrong_layout_or_invisible_cache(self):
        n = SPAN[2]
        for q_len, k_len, kv, causal in [(n, n, 3, True), (1, n + 1, 4, True), (n, n - 1, 4, False)]:
            with self.subTest(q_len=q_len, k_len=k_len), self.assertRaises(ValueError):
                intervention.zero_current_v(
                    sdpa, SPAN, [6], *tensors(q_len, k_len, kv), is_causal=causal, enable_gqa=True
                )


class HookTests(unittest.TestCase):
    def setUp(self):
        self.ops = SimpleNamespace(scaled_dot_product_attention=sdpa)
        self.block = SimpleNamespace(forward=self.forward)
        language = SimpleNamespace(layers={19: SimpleNamespace(self_attn=self.block)})
        self.model = SimpleNamespace(
            config=None, model=SimpleNamespace(language_model=language), generate=self.generate
        )
        self.mode = "normal"
        self.original = self.block.forward, self.model.generate
        self.span = SPAN
        spans = patch.object(intervention, "frame_span", side_effect=lambda *_: self.span)
        spans.start()
        self.addCleanup(spans.stop)

    def tearDown(self):
        self.assertIs(self.ops.scaled_dot_product_attention, sdpa)
        self.assertIs(self.block.forward, self.original[0])
        self.assertIs(self.model.generate, self.original[1])

    def forward(self, q_len, k_len):
        for _ in range({"missing": 0, "duplicate": 2}.get(self.mode, 1)):
            self.ops.scaled_dot_product_attention(
                *tensors(q_len, k_len), is_causal=q_len > 1, enable_gqa=True
            )

    def generate(self, **kwargs):
        self.assertTrue(kwargs["use_cache"] and kwargs["disable_compile"])
        self.assertFalse(kwargs["do_sample"])
        self.assertEqual(kwargs["num_beams"], 1)
        n = self.span[2]
        if self.mode != "unreached":
            self.block.forward(n, n)
            self.block.forward(1, n + (2 if self.mode == "stale" else 1))
        return SimpleNamespace(sequences=np.zeros((1, n + 2)))

    def test_reset_every_replan_and_same_baseline_policy(self):
        for heads in ([], [(19, 10), (19, 12)]):
            with intervention.intervene(self.model, self.ops, heads) as audit:
                for self.span in (SPAN, (73, 433, 435)):
                    self.model.generate(do_sample=True, num_beams=4)
            self.assertEqual(audit["replans"], 2)
            self.assertEqual(audit["generated_tokens"], 4)
            self.assertEqual(audit["sdpa_calls"], {19: 4} if heads else {})

    def test_rejects_hook_failures_and_restores_patches(self):
        for self.mode in ("missing", "duplicate", "unreached", "stale", "no_policy"):
            with (
                self.subTest(mode=self.mode),
                self.assertRaises(RuntimeError),
                intervention.intervene(self.model, self.ops, [(19, 10)]),
            ):
                if self.mode != "no_policy":
                    self.model.generate()

    def test_rejects_invalid_heads(self):
        for heads in ([(19, 10)] * 2, [(19, 16)], [(20, 1)]):
            with self.assertRaises(ValueError), intervention.intervene(self.model, self.ops, heads):
                self.fail("invalid head list accepted")
