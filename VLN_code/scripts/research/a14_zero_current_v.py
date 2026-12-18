"""Scoped, single-worker PanoVLN current-frame value intervention.

The softmax still sees every key. Only the value contribution of the 360
current ERP tokens is removed for the selected query heads. The shared
GQA cache, prefix rows and all other heads stay native.
"""

from collections import defaultdict
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

from a14_cf_metrics import HEADS
from a14_instruction_counterfactual_probe import frame_span


def zero_current_v(
    sdpa,
    span,
    heads,
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    *,
    scale=None,
    enable_gqa=False,
):
    """Re-evaluate just the selected heads, with the original causal/explicit mask."""
    start, end, prompt = span
    q_len, k_len = query.shape[2], key.shape[2]
    n_kv = key.shape[1]
    if (
        query.shape[:2] != (1, 16)
        or key.shape[0] != 1
        or value.shape[:3] != key.shape[:3]
        or not n_kv
        or 16 % n_kv
        or (n_kv != 16 and not enable_gqa)
        or dropout_p
        or not (0 < start < end < prompt <= k_len)
        or end - start != 360
    ):
        raise ValueError("Unexpected SDPA layout, dropout or ERP span")
    if q_len == k_len == prompt:
        first = start
    elif q_len == 1 and k_len > prompt and not is_causal:
        # SDPA's non-square implicit causal mask is upper-left aligned. It
        # would hide the entire image during single-query cached decoding.
        first = 0
    else:
        raise ValueError("Expected square prefill or a visible cached decode step")

    options = dict(attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale)
    output = sdpa(query, key, value, **options, enable_gqa=enable_gqa)
    if attn_mask is not None:
        if (
            attn_mask.ndim not in (2, 3, 4)
            or attn_mask.shape[-1] != k_len
            or attn_mask.shape[-2] not in (1, q_len)
        ):
            raise ValueError("Unexpected SDPA mask dimensions")
        if attn_mask.ndim >= 3 and attn_mask.shape[-3] != 1:
            if attn_mask.shape[-3] != 16:
                raise ValueError("Unexpected mask head count")
            options["attn_mask"] = attn_mask[..., heads, :, :]

    # List indexing copies K/V even if two query heads share a KV head.
    # Keep full query length so SDPA's causal diagonal does not move.
    kv = [h // (16 // n_kv) for h in heads]
    selected_v = value[:, kv]
    selected_v[:, :, start:end] = 0
    ablated = sdpa(query[:, heads], key[:, kv], selected_v, **options)
    output[:, heads, first:] = ablated[:, :, first:]
    return output


@contextmanager
def intercept(model, functional, span, groups):
    """Intercept language attention only. Restore every patch even on exceptions."""
    sdpa = functional.scaled_dot_product_attention
    counts = dict.fromkeys(groups, 0)

    def wrap(layer, forward):
        def attention(*args, **kwargs):
            step = counts[layer]

            def apply(query, key, value, *a, **kw):
                expected = (1 if step else span[2], span[2] + step)
                if counts[layer] != step or (query.shape[2], key.shape[2]) != expected:
                    raise RuntimeError(f"L{layer}: duplicate SDPA or inconsistent KV cache at step {step}")
                counts[layer] += 1
                return zero_current_v(sdpa, span, groups[layer], query, key, value, *a, **kw)

            with patch.object(functional, "scaled_dot_product_attention", apply):
                result = forward(*args, **kwargs)
            if counts[layer] != step + 1:
                raise RuntimeError(f"L{layer}: missing SDPA at step {step}")
            return result

        return attention

    with ExitStack() as stack:
        for layer in groups:
            block = model.model.language_model.layers[layer].self_attn
            stack.enter_context(patch.object(block, "forward", wrap(layer, block.forward)))
        yield counts


@contextmanager
def intervene(model, functional, heads):
    """One arm, many replans. Baseline uses identical greedy generation settings."""
    if len(set(heads)) != len(heads) or not set(heads).issubset(HEADS):
        raise ValueError("Duplicate or invalid zero-based full-attention head")
    groups = defaultdict(list)
    for layer, head in heads:
        groups[layer].append(head)
    generate = model.generate
    audit = {"replans": 0, "generated_tokens": 0, "sdpa_calls": dict.fromkeys(groups, 0)}

    def controlled(**inputs):
        # A different history length means a different span on every replan.
        span = frame_span(inputs, model.config)
        inputs.update(use_cache=True, do_sample=False, num_beams=1, disable_compile=True)
        with intercept(model, functional, span, groups) as counts:
            result = generate(**inputs)
        sequence = getattr(result, "sequences", result)
        tokens = sequence.shape[-1] - span[2]
        if tokens < 1 or any(n != tokens for n in counts.values()):
            raise RuntimeError(f"Incomplete SDPA coverage: {counts}, generated tokens={tokens}")
        audit["replans"] += 1
        audit["generated_tokens"] += tokens
        for layer, count in counts.items():
            audit["sdpa_calls"][layer] += count
        return result

    with patch.object(model, "generate", controlled):
        yield audit
    if not audit["replans"]:
        raise RuntimeError("Episode finished without a policy call")
