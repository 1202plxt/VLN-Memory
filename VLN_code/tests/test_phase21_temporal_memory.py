"""CPU checks using native tiny Qwen3.5 and PanoVGGT plus a queued-action controller."""

import sys
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import test_phase2_memory as fixtures

with patch.object(
    sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts/research"), *sys.path]
):
    import phase21_temporal_memory as memory
    from phase2_selection import parse_heads
    from phase21_temporal_selection import Settings

HEADS = parse_heads("tier10")


class Agent:
    """Every other step is a replan. Deliberately leave unexecuted turns in the queue."""

    def __init__(self):
        self.rgb_history = []
        self.model_generated_actions = []
        self.pending_action_queue = [3, 3, 3]
        self.max_memory_images = 5
        self.memory_pool_window_frames = 100
        self.selected = []
        self.model = SimpleNamespace(generate=self.generate, config=None)

    def _select_image_indices(self):
        step = len(self.rgb_history) - 1
        return list(range(step + 1)) if step <= 5 else [i * step // 5 for i in range(6)]

    def generate(self, **inputs):
        self.model_generated_actions.append(1)

    def act(self, obs, info, episode_id):
        step = len(self.rgb_history)
        self.rgb_history.append(step)
        if step % 2 == 0:
            indices = self._select_image_indices()
            self.selected.append(indices)
            self.model.generate(image_num_images=np.array(len(indices)))
        return {"action": 2 if step % 2 == 0 else 1}


@contextmanager
def fake_read(model, span, heads):
    yield {"azimuth": np.eye(30)[0]}


class PolicyTests(unittest.TestCase):
    def run_policy(self, arm, settings):
        agent = Agent()
        original = agent.model.generate
        with (
            patch.object(memory, "frame_span"),
            patch.object(memory, "observe_prompt", side_effect=fake_read) as observer,
            memory.TemporalPolicy(agent, arm, HEADS, settings, 15) as policy,
        ):
            for i in range(20):
                action = policy.act({}, {}, 1)
                policy.executed(action["action"])
            audit = policy.audit()
            self.assertEqual(observer.call_count, 10 if arm == "T3" else 0)
        self.assertEqual(original, agent.model.generate)
        self.assertEqual(len(agent.model_generated_actions), 10)
        self.assertEqual(audit["auxiliary_prefills"], 0)
        self.assertEqual(audit["history_tokens"], 70 * sum(len(idx) - 1 for idx in agent.selected))
        for i, (indices, d) in enumerate(zip(agent.selected, audit["decisions"])):
            self.assertEqual(indices, [*d["history_steps"], 2 * i])
            self.assertTrue(all(step < 2 * i for step in indices[:-1]))
            self.assertEqual(d["yaw_delta"], 15 if i else 0)
            self.assertEqual(d["turn_amount"], 15 if i else 0)
        return agent.selected, audit

    def test_native_and_queued_steps(self):
        selected, _ = self.run_policy("T0", Settings())
        self.assertEqual(selected[-1], [0, 3, 7, 10, 14, 18])
        for arm in ("T1", "T2", "T3"):
            selected, _ = self.run_policy(arm, Settings())
            self.assertTrue(all(step % 2 == 0 for ids in selected for step in ids))

    def test_shadow_is_read_only_and_all_never_runs_auxiliary(self):
        selected, audit = self.run_policy("T3", Settings())
        plain, other = self.run_policy("T3", Settings(shadow=False))
        self.assertEqual(selected, plain)
        self.assertIn("shadow", audit["decisions"][-1])
        self.assertNotIn("shadow", other["decisions"][-1])
        all_steps, _ = self.run_policy("T3", Settings(source="all"))
        self.assertIn(17, all_steps[-1])

    def test_bad_placeholder_count_and_cleanup(self):
        agent = Agent()
        with (
            self.assertRaisesRegex(RuntimeError, "image count"),
            memory.TemporalPolicy(agent, "T3", HEADS, Settings(), 15),
        ):
            agent.rgb_history.append(1)
            agent._select_image_indices()
            agent.model.generate(image_num_images=np.array(2))
        self.assertEqual(agent.model.generate, agent.generate)
        self.assertFalse(agent.model_generated_actions)


@unittest.skipUnless(fixtures.HAS_MODEL, "Tiny model requires torch and transformers")
class NativeObserverTests(unittest.TestCase):
    # Reuse only the offline model factory and synthetic native prompt fixture.
    @classmethod
    def setUpClass(cls):
        fixtures.TinyModelTests.setUpClass.__func__(cls)

    def test_exact_logits_positions_fusion_and_prefill_only(self):
        import torch

        model = self.model
        x = fixtures.TinyModelTests.prompt(2)
        span = memory.frame_span(x, model.config)
        seen = []

        def trace(module, args, kwargs):
            seen.append((kwargs["position_ids"].clone(), kwargs["inputs_embeds"].clone()))

        grids = []
        fusion = []

        def vision(module, args, kwargs):
            grids.append(kwargs["grid_thw"].tolist())

        def fused(module, args, out):
            fusion.append(out[0].clone())

        with ExitStack() as hooks:
            hooks.callback(
                model.model.language_model.register_forward_pre_hook(trace, with_kwargs=True).remove
            )
            hooks.callback(
                model.model.visual.register_forward_pre_hook(vision, with_kwargs=True).remove
            )
            hooks.callback(model.panovggt_mlp.register_forward_hook(fused).remove)
            baseline = fixtures.TinyModelTests.generate(self, x)
            before = seen.copy()
            seen.clear()
            original = torch.nn.functional.scaled_dot_product_attention
            with patch.object(memory, "observe_sdpa", wraps=memory.observe_sdpa) as observer:
                with memory.observe_prompt(model, span, HEADS) as state:
                    actual = fixtures.TinyModelTests.generate(self, x)
                observer.assert_called_once()
                self.assertEqual(observer.call_args.kwargs["layers"], [19, 23, 27])
            self.assertIs(original, torch.nn.functional.scaled_dot_product_attention)
        self.assertEqual(grids, [[[1, 10, 28], [1, 10, 28], [1, 24, 60]]] * 2)
        self.assertEqual(len(fusion), 2)
        self.assertEqual(len(seen), len(before))
        self.assertGreater(len(seen), 1)
        self.assertEqual(state["azimuth"].shape, (30,))
        self.assertAlmostEqual(state["azimuth"].sum(), 1)
        self.assertEqual(len(baseline.logits), len(actual.logits))
        pairs = [tuple(fusion), *zip(baseline.logits, actual.logits)]
        for native_step, observed_step in zip(before, seen):
            pairs.extend(zip(native_step, observed_step))
        for a, b in pairs:
            self.assertTrue(torch.isfinite(b).all())
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_cleanup_on_exception_and_missing_prefill(self):
        model = self.model
        language = model.model.language_model
        original = language.forward
        with (
            self.assertRaisesRegex(RuntimeError, "No SDPA"),
            memory.observe_prompt(model, (0, 360, 360), HEADS),
        ):
            pass
        self.assertEqual(language.forward, original)
        with self.assertRaisesRegex(ValueError, "Unexpected PanoVLN"):
            memory.frame_span(fixtures.TinyModelTests.prompt(1, dense=True), model.config)
