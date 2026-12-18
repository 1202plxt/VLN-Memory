"""Select 70 original, row-major ERP tokens from a 12 x 30 historical frame."""

import hashlib
import json
import re

import numpy as np
from a14_causal_rollout import TIER1
from a14_cf_metrics import HEADS

GRID = np.arange(360, dtype=np.int64).reshape(12, 30)


def parse_heads(text):
    """Resolve the frozen A14 panel or a comma-separated list of zero-based heads."""
    if text.strip() == "tier10":
        return TIER1
    if layer := re.fullmatch(r"L(19|23|27)", text.strip()):
        return tuple(head for head in TIER1 if head[0] == int(layer[1]))
    heads = []
    for part in text.split(","):
        match = re.fullmatch(r"L([0-9]+)H([0-9]+)", part.strip())
        if not match:
            raise ValueError("Expected tier10, L19/L23/L27 or a list like L19H10,L23H7")
        head = tuple(map(int, match.groups()))
        if head not in HEADS or head in heads:
            raise ValueError(f"Invalid or duplicate full-attention head: {part}")
        heads.append(head)
    return tuple(heads)


def _skeleton(primary, columns):
    """One unused token near the center of each of 2 x 11 spatial strata."""
    used = np.zeros(360, dtype=bool)
    used[primary] = True
    # Partition columns in the supplied circular order, preserving seam adjacency.
    for band in np.split(GRID, 2):
        for cell in np.array_split(band[:, columns], 11, axis=1):
            rows, cols = np.nonzero(~used[cell])
            if rows.size:
                d2 = (rows - (cell.shape[0] - 1) / 2) ** 2 + (cols - (cell.shape[1] - 1) / 2) ** 2
                i = np.argmin(d2)
                used[cell[rows[i], cols[i]]] = True

    # In the 2D arm a whole cell can already be covered. Redistribute its
    # anchor to the largest remaining spatial gap on the periodic ERP grid.
    while used.sum() < 70:
        free, taken = np.flatnonzero(~used), np.flatnonzero(used)
        dy = free[:, None] // 30 - taken // 30
        dx = np.abs(free[:, None] % 30 - taken % 30)
        nearest = (dy**2 + np.minimum(dx, 30 - dx) ** 2).min(axis=1)
        used[free[np.argmax(nearest)]] = True
    return np.flatnonzero(used).astype(np.int64, copy=False)


def select_tokens(arm, scores, episode_key, step, seed):
    """Return sorted original indices; step identifies the historical frame itself.

    B1/B2 reserve four adjacent full-height columns. B3 reserves the 48
    highest-scoring cells. Ties favor the first start or first row-major ID.
    """
    if arm == "B1_random_slice":
        # A frame receives the same slice across replans, worker counts and resumes.
        key = json.dumps([int(seed), *episode_key, int(step)], separators=(",", ":"))
        start = int.from_bytes(hashlib.sha256(key.encode()).digest(), "big") % 30
    elif arm in ("B2_target_slice", "B3_target_2d_topk"):
        scores = np.asarray(scores, dtype=np.float64)
        if scores.shape != (360,) or not np.isfinite(scores).all() or (scores < 0).any():
            raise ValueError("Expected 360 finite nonnegative ERP scores")
        if arm == "B3_target_2d_topk":
            primary = np.argsort(-scores, kind="stable")[:48]
            return _skeleton(primary, np.arange(30))
        mass = scores.reshape(12, 30).sum(axis=0)
        windows = (np.arange(30)[:, None] + np.arange(4)) % 30
        start = np.argmax(mass[windows].sum(axis=1))
    else:
        raise ValueError(f"Unknown memory arm: {arm}")

    columns = (start + np.arange(30)) % 30
    return _skeleton(GRID[:, columns[:4]].ravel(), columns[4:])
