"""Frozen PanoVLN memory for one online episode, batch size one, greedy SDPA.

Keep native prompts, image placeholders, temporal sampling and controller. The
processor still prepares low-resolution RGB placeholders. Only the current
image reaches the ViT in the sparse arms. No frame is read before it arrives.
"""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np
from a14_instruction_counterfactual_probe import frame_span, observe_sdpa, pack
from phase2_selection import select_tokens
from phase2_stats import ARMS

HISTORY_SOURCES = ("replan", "all")


def select_replan_indices(replan_steps, current_step, max_memory_images, memory_pool_window_frames):
    """Uniformly sample past cached replan steps within the env-step sliding window."""
    if current_step < 0:
        return []
    window_start = max(0, current_step + 1 - int(memory_pool_window_frames))
    pool = [s for s in replan_steps if window_start <= s < current_step]
    cap = max(0, int(max_memory_images))
    if not pool or cap == 0:
        return [current_step]
    if len(pool) <= cap:
        history = pool
    elif cap == 1:
        history = [pool[-1]]
    else:
        picks = np.linspace(0, len(pool) - 1, cap)
        history = [pool[int(round(x))] for x in picks]
    return [*history, current_step]


@dataclass
class Frame:
    """Post-merger features, including any current-image PanoVGGT residual."""

    step: int
    features: object
    scores: np.ndarray

    def compress(self, arm, key, seed):
        import torch

        indices = select_tokens(arm, self.scores, key, self.step, seed)
        ids = torch.as_tensor(indices, device=self.features.device, dtype=torch.long)
        return Memory(self.step, ids, self.features.index_select(0, ids))


@dataclass
class Memory:
    step: int
    ids: object
    features: object


def align_positions(inner, inputs, memory, positions, delta):
    """Match a virtual full-resolution sequence gathered at the retained IDs.

    Input positions are Qwen's three native rotary axes; the fourth (causal
    text axis) is prepended by GenerationMixin and must stay dense. Each
    history advances the spatial cursor by 30, not 14 or 70. The next text
    token starts after the full grid even when the last column was dropped.
    """
    import torch

    ids = inputs["input_ids"]
    if positions.shape != (3, 1, ids.size(1)) or delta.shape != (1, 1):
        raise RuntimeError("Expected native Qwen3.5 three-axis rotary positions")
    image = ids[0] == inner.config.image_token_id
    starts = (image & ~torch.roll(image, 1)).nonzero().flatten().tolist()
    if len(starts) != len(memory) + 1:
        raise RuntimeError("History spans do not match memory")
    grid = inputs["image_grid_thw"][-1]
    full = inner.get_vision_position_ids(
        0, grid, spatial_merge_size=inner.config.vision_config.spatial_merge_size, device=ids.device
    )
    pos = positions.clone()
    for start, frame in zip(starts, memory):
        base = pos[0, 0, start].clone()
        pos[:, 0, start : start + 70] = base + full.index_select(1, frame.ids)
        pos[:, :, start + 70 :] += 30 - 14
    return pos, delta + len(memory) * (30 - 14)


@contextmanager
def sparse_prefill(model, inputs, memory, heads):
    """One generation only. Keep native cached decode and the original fusion hook."""
    import torch

    span = frame_span(inputs, model.config)
    if len(memory) + 1 != inputs["image_grid_thw"].size(0):
        raise ValueError("Wrong number of 70-token memory frames")
    types = inputs.get("mm_token_type_ids")
    if types is None or not torch.equal(types, (inputs["input_ids"] == model.config.image_token_id).int()):
        raise ValueError("Expected an image-only multimodal prompt with matching token types")
    inner = model.model
    language = inner.language_model
    layers = sorted({layer for layer, _ in heads})
    if not layers or model.training or model.config.text_config._attn_implementation != "sdpa":
        raise ValueError("Memory readout requires frozen evaluation with SDPA and selected heads")
    context = {}
    get_features = inner.get_image_features
    get_rope = inner.get_rope_index
    forward = language.forward
    fused = model._panovggt_enabled()
    # PanoVLN retains the original method inside its installed fusion hook.
    # Call this lower-level encoder only on the current frame, then let the
    # native hook see the original full grid and original current index.
    encode = inner._pano_origin_get_image_features if fused else get_features

    def encode_current(pixel_values, image_grid_thw, **kwargs):
        if pixel_values.size(0) != (360 + 70 * len(memory)) * merge_area:
            raise RuntimeError("Unexpected flattened vision patch count")
        result = encode(
            pixel_values=pixel_values[-360 * merge_area :],
            image_grid_thw=image_grid_thw[-1:],
            **kwargs,
        )
        (current,) = result.pooler_output
        result.pooler_output = (*[m.features for m in memory], current)
        return result

    def features(pixel_values, image_grid_thw, **kwargs):
        if "features" in context or (fused and not model._runtime_grid_matches_image_grid(image_grid_thw)):
            raise RuntimeError("Unexpected image encoding or lost PanoVGGT context")
        if fused:
            with patch.object(inner, "_pano_origin_get_image_features", encode_current):
                output = get_features(pixel_values, image_grid_thw, **kwargs)
        else:
            output = encode_current(pixel_values, image_grid_thw, **kwargs)
        chunks = output.pooler_output
        if [t.shape[0] for t in chunks] != [70] * len(memory) + [360]:
            raise RuntimeError("Expected 70 tokens per history and 360 current tokens")
        context["features"] = chunks[-1].detach().clone()
        return output

    def rope(*args, **kwargs):
        if "rope" in context:
            raise RuntimeError("Unexpected repeated mRoPE construction")
        context["rope"] = True
        return align_positions(inner, inputs, memory, *get_rope(*args, **kwargs))

    def read(*args, **kwargs):
        if "scores" in context:  # Cached decode must not overwrite the decision readout.
            return forward(*args, **kwargs)
        with observe_sdpa(model, torch.nn.functional, span, layers=layers) as weights:
            output = forward(*args, **kwargs)
        scores = np.mean([weights[layer][head] for layer, head in heads], axis=0)
        if not np.isfinite(scores).all() or not np.isclose(scores.sum(), 1):
            raise RuntimeError("Invalid per-frame target probabilities")
        context["scores"] = scores
        return output

    def check_geometry(module, args, output):
        if "fusion" in context or len(output) != 1 or output[0].shape[0] != 360:
            raise RuntimeError("Expected a single full-current-frame geometry residual")
        context["fusion"] = True

    merge_area = model.config.vision_config.spatial_merge_size**2
    with ExitStack() as stack:
        if fused:
            stack.callback(model.panovggt_mlp.register_forward_hook(check_geometry).remove)
        stack.enter_context(patch.object(inner, "get_image_features", features))
        stack.enter_context(patch.object(inner, "get_rope_index", rope))
        stack.enter_context(patch.object(language, "forward", read))
        yield context
    if fused and not context.pop("fusion", False):
        raise RuntimeError("PanoVGGT enabled but geometry was not applied")
    if set(context) != {"scores", "features", "rope"} or not torch.isfinite(context["features"]).all():
        raise RuntimeError("Incomplete or non-finite memory prefill")


class MemoryPolicy:
    """An episode-local adapter for frozen PanoVLN sparse history memory.

    In default ``history_source="replan"`` mode, only decision/replan frames
    are cached and sampled as history (zero auxiliary prefills). In legacy
    ``history_source="all"`` mode, non-replan observations run a read-only
    single-token prefill so native all-step sampling can read any frame.
    """

    def __init__(
        self,
        native,
        agent,
        arm,
        key,
        heads,
        seed,
        *,
        history_source="replan",
        b0_replan_history=False,
    ):
        if arm not in ARMS:
            raise ValueError(f"Unknown arm {arm}")
        if history_source not in HISTORY_SOURCES:
            raise ValueError(f"Unknown history_source {history_source}")
        self.native, self.agent, self.arm = native, agent, arm
        self.key, self.heads, self.seed = key, heads, seed
        self.history_source = history_source
        self.b0_replan_history = bool(b0_replan_history)
        self.use_replan_selector = history_source == "replan" and (
            arm != "B0_native" or self.b0_replan_history
        )
        self.cache = {}
        self.replan_steps = []
        self.steps = self.replans = self.auxiliary = self.history_slots = 0
        self.generate = agent.model.generate
        self._stack = None

    def __enter__(self):
        if self.agent.rgb_history or self.steps:
            raise RuntimeError("Reset before opening a fresh episode")
        self._stack = ExitStack()
        self._stack.enter_context(patch.object(self.agent.model, "generate", self._generate))
        if self.use_replan_selector:
            self._stack.enter_context(
                patch.object(self.agent, "_select_image_indices", self._select_image_indices)
            )
        return self

    def __exit__(self, *exc):
        if self._stack is not None:
            self._stack.close()
            self._stack = None
        self.cache.clear()
        self.replan_steps.clear()

    def _select_image_indices(self):
        current = len(self.agent.rgb_history) - 1
        max_memory = getattr(self.agent, "max_memory_images", 10)
        return select_replan_indices(
            self.replan_steps,
            current,
            max_memory,
            self.agent.memory_pool_window_frames,
        )

    def _history(self, indices):
        if (
            not indices
            or indices[-1] != self.steps
            or list(indices) != sorted(set(indices))
            or indices[0] < max(0, self.steps + 1 - self.agent.memory_pool_window_frames)
        ):
            raise ValueError("Invalid temporal selection or future frame")
        history = []
        for index in indices[:-1]:
            entry = self.cache.get(index)
            if entry is None or entry.step != index:
                raise RuntimeError(f"Missing or mismatched historical frame {index}")
            if isinstance(entry, Frame):
                # Materialize once and release the full 360-vector tensor.
                entry = entry.compress(self.arm, self.key, self.seed)
                self.cache[index] = entry
            history.append(entry)
        return history

    def _generate(self, *, auxiliary=False, **inputs):
        import torch

        agent = self.agent
        indices = agent._select_image_indices()
        if len(indices) != int(inputs["image_num_images"].item()) or len(agent.rgb_history) != self.steps + 1:
            raise RuntimeError("Memory selection and prompt disagree")
        if not auxiliary:
            self.replans += 1
            self.history_slots += len(indices) - 1
        inputs.update(num_beams=1, use_cache=True, disable_compile=True, do_sample=False)
        if self.arm == "B0_native":
            frame_span(inputs, agent.model.config)
            result = self.generate(**inputs)
            if not auxiliary:
                self.replan_steps.append(self.steps)
            return result
        history = self._history(indices)
        if self.steps in self.cache:
            raise RuntimeError("Repeated current-frame prefill")
        with torch.inference_mode(), sparse_prefill(agent.model, inputs, history, self.heads) as state:
            result = self.generate(**inputs)
        self.cache[self.steps] = Frame(self.steps, state["features"], state["scores"])
        if not auxiliary:
            self.replan_steps.append(self.steps)
        return result

    def act(self, observations, info, episode_id):
        if str(episode_id) != self.key[1] or len(self.agent.rgb_history) != self.steps:
            raise RuntimeError("Unexpected episode or frame index")
        action = self.agent.act(observations, info, episode_id)
        if self.history_source == "all" and self.arm != "B0_native" and self.steps not in self.cache:
            indices = self.agent._select_image_indices()
            images = self.agent._prepare_selected_images(indices)
            inputs = pack(
                self.native,
                self.agent,
                observations["instruction"]["text"],
                images,
                self.agent.rgb_history[-1],
            )
            self._generate(
                auxiliary=True,
                max_new_tokens=1,
                **{name: v.to(self.agent.device) for name, v in inputs.items()},
            )
            self.auxiliary += 1
        self.steps += 1
        self.cache.pop(self.steps - self.agent.memory_pool_window_frames, None)
        return action

    def audit(self):
        if not self.replans or self.replans != len(self.agent.model_generated_actions):
            raise RuntimeError("Incomplete coverage of the episode")
        if self.history_source == "all" and self.arm != "B0_native":
            if self.replans + self.auxiliary != self.steps:
                raise RuntimeError("Incomplete coverage of the episode")
        elif self.auxiliary != 0:
            raise RuntimeError("Unexpected auxiliary prefills in replan/native mode")
        return {
            "replans": self.replans,
            "auxiliary_prefills": self.auxiliary,
            "history_slots": self.history_slots,
            "history_tokens": 70 * self.history_slots,
        }
