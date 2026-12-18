"""CPU-only geometry, stratification and paired statistics for the A14 probe."""

import random
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

LAYERS = tuple(range(3, 32, 4))
HEADS = tuple((layer, head) for layer in LAYERS for head in range(16))
ANGLES = np.tile(np.arange(30) * 12 - 174, 12)
HORIZONS = ("0.85", "1.50", "2.00", "arc_0.85_2.0")
SLICES = ("cold", "warm_front", "warm_turn", "turn_upcoming")
METRICS = (
    "mass_orig",
    "mass_cf",
    "delta_inst",
    "hit1_orig",
    "hit1_cf",
    "delta_hit1",
    "tv_shift",
    "lift_orig",
    "lift_cf",
)
DRAWS = 5000


def episode_key(scene, episode):
    # Habitat can use either full scene filenames or bare scene IDs.
    name = str(scene).replace("\\", "/").split("/")[-1]
    return name.removesuffix(".glb").removesuffix(".basis"), str(episode)


@dataclass
class State:
    row: dict
    slices: tuple
    gap: float
    bearings: np.ndarray
    masks: np.ndarray

    @property
    def key(self):
        return episode_key(self.row["scene_id"], self.row["episode_id"])


class Excluded(ValueError):
    """Valid input state outside the A14 common evaluation set."""


def sector(bearings):
    error = (ANGLES - np.atleast_1d(bearings)[:, None] + 180) % 360 - 180
    return (np.abs(error) <= 24).any(axis=0)


def geometry(row):
    p, q, path = (np.asarray(row[k], dtype=float) for k in ("position", "rotation_wxyz", "reference_path"))
    if (
        p.shape != (3,)
        or q.shape != (4,)
        or path.ndim != 2
        or path.shape[1] != 3
        or not all(np.isfinite(x).all() for x in (p, q, path))
        or np.linalg.norm(q) < 1e-8
    ):
        raise ValueError(f"Invalid pose/reference in {row['state_id']}")
    if len(path) < 2:
        raise Excluded("short_path")
    path = path[np.r_[True, np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-6]]
    if len(path) < 2:
        raise Excluded("short_path")
    d = np.diff(path, axis=0)
    lengths = np.linalg.norm(d, axis=1)
    cum = np.r_[0.0, lengths.cumsum()]
    t = np.clip(((p - path[:-1]) * d).sum(1) / lengths**2, 0, 1)
    proj = path[:-1] + t[:, None] * d
    distances = np.linalg.norm(proj - p, axis=1)
    progress = cum[:-1] + t * lengths
    i = distances.argmin()
    gap, s = distances[i], progress[i]
    if gap > 0.65:
        raise Excluded("off_route")
    if abs(proj[i, 1] - p[1]) > 0.35:
        raise Excluded("elevation")
    if np.any((distances <= gap + 0.2) & (abs(progress - s) > 1)):
        raise Excluded("ambiguous")
    # Preserve the same support as the A14 sweep including its 2.5 m horizon.
    if s + 2.5 > cum[-1]:
        raise Excluded("near_end")
    w, x, y, z = q / np.linalg.norm(q)
    forward = np.array([-2 * (x * z + w * y), 2 * (x * x + y * y) - 1])
    if np.linalg.norm(forward) < 0.5:
        raise Excluded("vertical_heading")
    points = s + np.r_[0.85, 1.5, 2.0, np.linspace(0.85, 2.0, 12)]
    v = np.stack([np.interp(points, cum, path[:, j]) - p[j] for j in (0, 2)], axis=1)
    if np.min(np.linalg.norm(v, axis=1)) < 0.2:
        raise Excluded("short_vector")
    side = forward[0] * v[:, 1] - forward[1] * v[:, 0]
    angles = np.degrees(np.arctan2(side, v @ forward))
    masks = np.stack([sector(a) for a in (*angles[:3], angles[3:])])
    if int(row["history_images"]) == 0:
        slices = ("cold",)
    elif abs(angles[0]) > 24:
        slices = ("warm_turn",)
    elif abs(angles[2]) > 24:
        slices = ("warm_front", "turn_upcoming")
    else:
        slices = ("warm_front",)
    return State(row, slices, float(gap), angles[:3], masks)


def stratify(states, limit, seed):
    """Sample mutually exclusive strata, redistributing unfilled quotas."""
    buckets = {s: [] for s in SLICES}
    for state in sorted(states, key=lambda s: (s.key, str(s.row["state_id"]))):
        buckets[state.slices[-1]].append(state)
    rng = random.Random(seed)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    selected = []
    while len(selected) < limit and any(buckets.values()):
        for bucket in buckets.values():
            if bucket and len(selected) < limit:
                selected.append(bucket.pop())
    return selected


def measurements(orig, cf, masks):
    """Return [horizon, head, metric]. Both inputs are frame-conditional probabilities."""
    p = np.asarray([orig, cf], dtype=np.float64)
    if (
        p.shape != (2, 128, 360)
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not np.allclose(p.sum(-1), 1.0, atol=1e-6)
    ):
        raise ValueError("Invalid current-frame probabilities")
    area = masks.mean(axis=1, keepdims=True)
    if masks.shape != (4, 360) or (area == 0).any():
        raise ValueError("Invalid target masks")
    a, b = np.einsum("cij,hj->chi", p, masks)
    ha, hb = (masks[:, v.argmax(axis=1)].astype(float) for v in p)
    tv = 0.5 * np.abs(p[0] - p[1]).sum(axis=1)
    return np.stack([a, b, a - b, ha, hb, ha - hb, np.broadcast_to(tv, a.shape), a / area, b / area], axis=-1)


def aggregate(records, seed):
    """records contains (State, measurements) pairs. Bootstrap whole paired episodes."""
    for group in ("all", *SLICES):
        episodes = defaultdict(list)
        for state, values in records:
            if group == "all" or group in state.slices:
                episodes[state.key].append(values)
        if not episodes:
            continue
        means = np.stack([np.mean(episodes[k], axis=0) for k in sorted(episodes)])
        n = len(means)
        avg = means.mean(axis=0)
        counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=DRAWS)
        for h, horizon in enumerate(HORIZONS):
            # One draw matrix shared across conditions, heads and targets. Bound RAM
            # by reducing a single metric at a time, not [draws, states, heads].
            ci = {}
            if n > 1:
                for j, name in enumerate(METRICS):
                    draws = counts @ means[:, h, :, j] / n
                    ci[name] = np.quantile(draws, [0.025, 0.975], axis=0)
            for i, (layer, head) in enumerate(HEADS):
                row = {
                    "slice": group,
                    "horizon": horizon,
                    "layer": layer,
                    "head": head,
                    "episodes": n,
                    "states": sum(map(len, episodes.values())),
                }
                for j, name in enumerate(METRICS):
                    row[name] = avg[h, i, j]
                    row[name + "_lo"] = ci[name][0, i] if n > 1 else ""
                    row[name + "_hi"] = ci[name][1, i] if n > 1 else ""
                yield row


def rank_heads(summary):
    """Conservative screening on the weaker of the two warm arc contrasts."""
    rows = {(r["slice"], r["layer"], r["head"]): r for r in summary if r["horizon"] == HORIZONS[-1]}
    ranking = []
    for layer, head in HEADS:
        front, turn = (rows.get((s, layer, head)) for s in ("warm_front", "warm_turn"))
        if not front or not turn:
            continue
        entry = {
            "layer": layer,
            "head": head,
            "score": min(front["delta_inst"], turn["delta_inst"]),
            "min_lift": min(front["lift_orig"], turn["lift_orig"]),
        }
        entry["both_positive_aligned"] = entry["score"] > 0 and entry["min_lift"] > 1
        for group in SLICES:
            r = rows.get((group, layer, head), {})
            for name in ("delta_inst", "mass_orig", "tv_shift"):
                entry[f"{group}_{name}"] = r.get(name, "")
        ranking.append(entry)
    return sorted(ranking, key=lambda r: (-int(r["both_positive_aligned"]), -r["score"], -r["min_lift"]))
