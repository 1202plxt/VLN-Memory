"""Paired episode statistics for closed-loop A14 head interventions."""

import numpy as np
from a14_cf_metrics import DRAWS

METRICS = ("success", "spl", "oracle_success", "distance_to_goal", "path_length", "steps")
BINARY = ("success", "oracle_success")


def _scores(record, key, arm):
    try:
        values = np.asarray([record[name] for name in METRICS])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Missing or malformed outcomes for {key} in {arm}") from exc
    if (
        values.shape != (len(METRICS),)
        or values.dtype.kind not in "biuf"
        or not np.isfinite(values).all()
        or (values < 0).any()
        or record["spl"] > 1
        or any(record[name] not in (0, 1) for name in BINARY)
    ):
        raise ValueError(f"Invalid outcomes for {key} in {arm}")
    return values.astype(float)


def summarize(results, arms, seed):
    """Use one row per (scene, episode), pairing all conditions before resampling.

    All contrasts are first arm minus second in native units. A positive success
    delta vs target means the target intervention hurts more. CIs are pointwise,
    conditional on the fixed head sets sampled for this experiment.
    """
    arms = list(arms)
    expected = set(arms)
    random_arms = [a for a in arms if a.startswith("random_") and a != "random_mean"]
    if (
        len(expected) != len(arms)
        or not {"baseline", "target"} <= expected
        or not random_arms
        or expected - {"baseline", "target", "static", *random_arms}
    ):
        raise ValueError(f"Invalid intervention arms: {arms}")
    n = len(results)
    if not n:
        raise ValueError("No paired episodes")
    for key, row in results.items():
        if set(row) != expected:
            raise ValueError(f"Incomplete or unexpected arms for {key}: {set(row) ^ expected}")
    keys = sorted(results)
    scores = {a: np.stack([_scores(results[k][a], k, a) for k in keys]) for a in arms}
    # Random head sets are repeated conditions on each episode, not extra episodes.
    scores["random_mean"] = np.mean([scores[a] for a in random_arms], axis=0)
    means = {a: dict(zip(METRICS, values.mean(axis=0).tolist())) for a, values in scores.items()}

    pairs = [("baseline", a) for a in scores if a != "baseline"]
    pairs.extend((a, "target") for a in scores if a not in ("baseline", "target"))
    deltas = np.stack([scores[a] - scores[b] for a, b in pairs], axis=1)
    if n > 1:
        # One multinomial count vector per draw shared by every metric and contrast.
        counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=DRAWS)
        draws = (counts @ deltas.reshape(n, -1)).reshape(DRAWS, len(pairs), len(METRICS)) / n
        lo, hi = np.quantile(draws, (0.025, 0.975), axis=0)

    contrasts = {}
    for i, (a, b) in enumerate(pairs):
        stats = {}
        for j, metric in enumerate(METRICS):
            d = deltas[:, i, j]
            estimate = {
                "delta": float(d.mean()),
                "lo": float(lo[i, j]) if n > 1 else None,
                "hi": float(hi[i, j]) if n > 1 else None,
            }
            if metric in BINARY and "random_mean" not in (a, b):
                estimate.update(wins=int((d > 0).sum()), losses=int((d < 0).sum()))
            stats[metric] = estimate
        contrasts[f"{a}_minus_{b}"] = stats
    return {"episodes": n, "seed": int(seed), "draws": DRAWS, "means": means, "contrasts": contrasts}
