"""Paired, episode-equal summaries for the four Phase 2 memory policies."""

import numpy as np

ARMS = ("B0_native", "B1_random_slice", "B2_target_slice", "B3_target_2d_topk")
METRICS = ("success", "spl", "distance_to_goal", "oracle_success", "steps", "ms_per_step", "peak_mb")
PAIRS = ((2, 0), (2, 1), (2, 3), (1, 0))
DRAWS = 5000


def _scores(row, key, arm):
    try:
        scores = np.asarray([row[m] for m in METRICS])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Missing or malformed outcomes for {key} in {arm}") from exc
    if (
        scores.shape != (len(METRICS),)
        or scores.dtype.kind not in "biuf"
        or not np.isfinite(scores).all()
        or (scores < 0).any()
        or row["success"] not in (0, 1)
        or row["oracle_success"] not in (0, 1)
        or row["spl"] > 1
        or row["steps"] < 1
        or row["steps"] != int(row["steps"])
    ):
        raise ValueError(f"Invalid outcomes for {key} in {arm}")
    return scores.astype(float)


def _table(scores, rng):
    n = len(scores)
    if n == 0:
        return {"episodes": 0}
    means, efficiency = {}, {}
    for i, arm in enumerate(ARMS):
        values = scores[:, i]
        means[arm] = dict(zip(METRICS, values.mean(axis=0).tolist()))
        steps = values[:, METRICS.index("steps")]
        latency = values[:, METRICS.index("ms_per_step")]
        efficiency[arm] = {
            "weighted_ms_per_step": float(np.average(latency, weights=steps)),
            "max_ms_per_step": float(latency.max()),  # Maximum of episode means.
            "max_peak_mb": float(values[:, METRICS.index("peak_mb")].max()),
        }

    # Subtract within each episode and share draws across all contrasts and outcomes.
    deltas = np.stack([scores[:, a] - scores[:, b] for a, b in PAIRS], axis=1)
    if n > 1:
        counts = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS)
        draws = (counts @ deltas.reshape(n, -1)).reshape(DRAWS, len(PAIRS), len(METRICS)) / n
        lo, hi = np.quantile(draws, (0.025, 0.975), axis=0)
    contrasts = {}
    for i, (a, b) in enumerate(PAIRS):
        metrics = {}
        for j, metric in enumerate(METRICS):
            d = deltas[:, i, j]
            metrics[metric] = {
                "delta": float(d.mean()),
                "lo": float(lo[i, j]) if n > 1 else None,
                "hi": float(hi[i, j]) if n > 1 else None,
            }
            if metric in ("success", "oracle_success"):
                metrics[metric].update(wins=int((d > 0).sum()), losses=int((d < 0).sum()))
        contrasts[f"B{a}-B{b}"] = metrics
    return {"episodes": n, "means": means, "efficiency": efficiency, "contrasts": contrasts}


def summarize(results, seed):
    """Use complete (scene, episode) pairs. Deltas are left minus right in native units."""
    if not results:
        raise ValueError("No paired episodes")
    rows = []
    for key in sorted(results):
        row = results[key]
        if set(row) != set(ARMS):
            raise ValueError(f"Missing or unexpected arms for {key}: {set(row) ^ set(ARMS)}")
        rows.append([_scores(row[arm], key, arm) for arm in ARMS])
    scores = np.asarray(rows)
    rng = np.random.default_rng(seed)
    report = _table(scores, rng)
    report.update(seed=int(seed), draws=DRAWS)
    steps = scores[:, 0, METRICS.index("steps")]
    report["bin_note"] = "Descriptive only. All arms use the same episodes grouped by B0 steps."
    report["baseline_step_bins"] = {
        "<50": _table(scores[steps < 50], rng),
        "50-99": _table(scores[(steps >= 50) & (steps < 100)], rng),
        ">=100": _table(scores[steps >= 100], rng),
    }
    return report
