"""Causal temporal selection over past PanoVLN frames. No model or simulator imports."""

from dataclasses import dataclass

import numpy as np
from phase2_memory import select_replan_indices

ARMS = ("T0", "T1", "T2", "T3")
DEFAULT_SLOTS = {4: (1, 2, 1), 5: (2, 2, 1), 6: (2, 2, 2), 8: (3, 3, 2), 10: (5, 3, 2)}


@dataclass(frozen=True)
class Settings:
    slots: tuple = DEFAULT_SLOTS[5]
    window: int = 100
    gap: int = 2
    source: str = "replan"
    compensate: bool = True
    shadow: bool = True

    @property
    def k(self):
        return sum(self.slots)

    def __post_init__(self):
        if len(self.slots) != 3 or min(self.slots) < 1 or self.k > 10:
            raise ValueError("Expected three positive slot counts with total <= 10")
        if self.window < 1 or self.gap < 1 or self.source not in ("replan", "all"):
            raise ValueError("Invalid temporal selection settings")


def motion(actions, angle):
    """Executed actions since the previous replan, including its first action."""
    if not np.isfinite(angle) or angle <= 0 or any(a not in (0, 1, 2, 3) for a in actions):
        raise ValueError("Invalid Habitat turn angle or action")
    left, right = actions.count(2), actions.count(3)
    return (left - right) * angle, (left + right) * angle


def probability(values):
    p = np.asarray(values, dtype=float)
    if p.shape != (30,) or not np.isfinite(p).all() or p.min() < 0 or p.sum() <= 0:
        raise ValueError("Invalid ERP distribution")
    return p / p.sum()


def azimuth(weights, heads):
    patches = np.array([weights[layer][head] for layer, head in heads], dtype=float)
    if (
        patches.shape != (len(heads), 360)
        or not heads
        or not np.isfinite(patches).all()
        or patches.min() < 0
        or (patches.sum(axis=1) <= 0).any()
    ):
        raise ValueError("Invalid per-head current-frame attention")
    patches /= patches.sum(axis=1, keepdims=True)
    return probability(patches.mean(axis=0).reshape(12, 30).sum(axis=0))


def rotate(previous, yaw):
    """ERP columns increase rightward. A left turn moves static objects to the right."""
    p = probability(previous)
    shift = yaw / 12.0
    k = int(np.floor(shift))
    frac = shift - k
    return (1 - frac) * np.roll(p, k) + frac * np.roll(p, k + 1)


def entropy(p):
    positive = p[p > 0]
    return float(-positive @ np.log2(positive))


def jsd(a, b):
    p, q = probability(a), probability(b)
    return float(np.clip(entropy((p + q) / 2) - (entropy(p) + entropy(q)) / 2, 0, 1))


def attention_event(current, previous, yaw, compensate):
    p = probability(current)
    q = probability(previous) if previous is not None else p
    raw = jsd(p, q)
    corrected = jsd(p, rotate(q, yaw)) if previous is not None else 0.0
    return {
        "jsd_raw": raw,
        "jsd_compensated": corrected,
        "entropy": entropy(p),
        "entropy_delta": entropy(p) - entropy(q),
        "peak_mass": float(p.max()),
        "target_score": corrected if compensate else raw,
    }


def mixed_slots(pool, replans, scores, settings):
    """Shared T2/T3 algorithm. Only replans may supply genuine event slots."""
    coverage, events, recent = settings.slots
    fixed = pool[-recent:]
    older = pool[:-recent]
    # Left endpoints of equal intervals, including the oldest visible frame.
    fixed = fixed + [older[i * len(older) // coverage] for i in range(coverage)]
    ranks = {s: i for i, s in enumerate(replans)}
    remaining = set(pool) - set(fixed)
    selected = []

    def distance(step):
        return min(abs(step - s) for s in fixed + selected)

    # Break equal scores (including zero-turn stretches) by temporal coverage.
    for gap in (settings.gap, 1):
        while len(selected) < events:
            eligible = [
                s
                for s in remaining
                if s in ranks and all(abs(ranks[s] - ranks[t]) >= gap for t in selected)
            ]
            if not eligible:
                break
            best = max(eligible, key=lambda s: (scores[s], distance(s), -s))
            remaining.remove(best)
            selected.append(best)
        if gap == settings.gap:
            strict = len(selected)
    # In all-step mode there can be fewer available replans than event slots.
    fallback = []
    while len(selected) + len(fallback) < events:
        best = max(
            remaining, key=lambda s: (min(abs(s - t) for t in fixed + selected + fallback), -s)
        )
        remaining.remove(best)
        fallback.append(best)
    return sorted(fixed + selected + fallback), sorted(selected), events - strict


def select_history(arm, current, records, settings, native=None):
    """records contain completed planning steps only. Current is never a candidate."""
    start = max(0, current + 1 - settings.window)
    past = [r for r in records if r["env_step"] >= start]
    replans = [r["env_step"] for r in past]
    if replans != sorted(set(replans)) or any(s >= current for s in replans):
        raise ValueError("Duplicate, unordered or future planning frames")
    use_all = arm == "T0" or (arm in ("T2", "T3") and settings.source == "all")
    pool = list(range(start, current)) if use_all else replans
    k = settings.k
    events, fallback = [], 0
    if arm == "T0":
        if not native or native[-1] != current:
            raise ValueError("Expected native selection including the current frame")
        history = native[:-1]
    elif arm == "T1":
        history = select_replan_indices(replans, current, k, settings.window)[:-1]
    elif arm in ("T2", "T3"):
        if len(pool) <= k:
            history = pool
        else:
            field = "turn_amount" if arm == "T2" else "target_score"
            scores = {r["env_step"]: r[field] for r in past}
            history, events, fallback = mixed_slots(pool, replans, scores, settings)
    else:
        raise ValueError(f"Unknown arm {arm}")
    if (
        history != sorted(set(history))
        or not set(history).issubset(pool)
        or len(history) != min(k, len(pool))
    ):
        raise ValueError("Invalid history budget, order or time window")
    return {
        "env_step": current,
        "replan_index": len(records),
        "n_candidates": len(pool),
        "n_replan_candidates": len(replans),
        "n_selected": len(history),
        "selection_triggered": len(pool) > k,
        "budget_full": len(history) == k,
        "history_steps": history,
        "history_span": current - history[0] if history else 0,
        "event_steps": events,
        "event_slots_filled": len(events),
        "event_fallback_count": fallback,
    }


def shadow_choices(row, records, settings):
    """Compare on the actual T3 prefix. T1 has no event slots, so use membership."""
    selected, events = set(row["history_steps"]), set(row["event_steps"])
    audit = {}
    for arm in ("T1", "T2"):
        other = select_history(arm, row["env_step"], records, settings)
        history = set(other["history_steps"])
        reference = history if arm == "T1" else set(other["event_steps"])
        replaced = len(selected - history)
        suffix = "_t3_" + arm.lower()
        audit["history" + suffix] = other["history_steps"]
        audit["overlap" + suffix] = len(selected & history) / len(selected) if selected else None
        audit["event_overlap" + suffix] = len(events & reference) / len(events) if events else None
        audit["n_replaced" + suffix] = replaced
        audit["selection_changed" + suffix] = selected != history
    return audit
