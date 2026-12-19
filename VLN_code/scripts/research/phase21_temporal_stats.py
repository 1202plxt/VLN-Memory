"""Paired episode bootstrap, stopping outcomes and within-prefix selector diagnostics."""

import numpy as np
from phase2_stats import DRAWS, METRICS, _scores

PAIRS = (("T3", "T1"), ("T3", "T2"), ("T3", "T0"), ("T2", "T1"), ("T1", "T0"))
OUTCOMES = (
    *METRICS,
    "oracle_gap",
    "oracle_at_50",
    "oracle_at_100",
    "stopped",
    "timeout",
    "timeout_500",
    "oracle_fail_stop",
    "oracle_fail_timeout",
    "seconds_per_episode",
    "wall_seconds",
    "ms_per_replan",
    "replans",
    "mean_history_frames",
    "mean_history_tokens",
)


def stop_metrics(actions, first_reach, success, oracle, limit):
    """Use the first observed Habitat OracleSuccess, including initial step 0."""
    if not actions or any(a not in (0, 1, 2, 3) for a in actions) or 0 in actions[:-1]:
        raise ValueError("Invalid executed action history")
    n = len(actions)
    if (
        bool(oracle) != (first_reach is not None)
        or first_reach is not None
        and not 0 <= first_reach <= n
    ):
        raise ValueError("Invalid first reach step")
    stopped = actions[-1] == 0
    timeout = not stopped and n == limit
    failed = bool(oracle) and not success
    return {
        "stopped": stopped,
        "timeout": timeout,
        "timeout_500": timeout and n == 500,
        "termination": "stop" if stopped else "timeout" if timeout else "other",
        "oracle_gap": oracle - success,
        "oracle_fail_stop": failed and stopped,
        "oracle_fail_timeout": failed and timeout,
        "first_reach_step": first_reach,
        "post_reach_steps": n - first_reach if oracle else None,
        "oracle_at_50": bool(oracle) and first_reach <= 50,
        "oracle_at_100": bool(oracle) and first_reach <= 100,
    }


def mean(values):
    valid = [v for v in values if v is not None]
    return float(np.mean(valid)) if valid else None


def diagnostics(rows):
    decisions = [d for row in rows for d in row["decisions"]]
    triggered = [d for d in decisions if d["selection_triggered"]]
    counts = [sum(d["selection_triggered"] for d in row["decisions"]) for row in rows]
    result = {
        "n_replans": len(decisions),
        "n_triggered": len(triggered),
        "trigger_rate": len(triggered) / len(decisions),
        "episode_mean_trigger_rate": mean(c / r["replans"] for c, r in zip(counts, rows)),
        "episode_trigger_coverage": mean(c > 0 for c in counts),
        "mean_triggers_per_episode": mean(counts),
        "mean_candidates": mean(d["n_candidates"] for d in decisions),
        "mean_replan_candidates": mean(d["n_replan_candidates"] for d in decisions),
        "event_fallback_count": sum(d["event_fallback_count"] for d in decisions),
        "mean_post_reach_steps": mean(r["post_reach_steps"] for r in rows),
        "mean_post_reach_failed": mean(r["post_reach_steps"] for r in rows if r["oracle_gap"] > 0),
        "weighted_ms_per_step": 1000
        * sum(r["seconds_per_episode"] for r in rows)
        / sum(r["steps"] for r in rows),
        "max_peak_mb": max(r["peak_mb"] for r in rows),
    }
    for field in ("stopped", "timeout", "timeout_500", "oracle_fail_stop", "oracle_fail_timeout"):
        result[field + "_count"] = sum(r[field] for r in rows)
    if "shadow" in decisions[0]:
        for name, group in (("shadow_all", decisions), ("shadow_triggered", triggered)):
            fields = [key for key in decisions[0]["shadow"] if not key.startswith("history_")]
            result[name] = {k: mean(d["shadow"][k] for d in group) for k in fields}
            result[name]["n_event_comparisons"] = sum(bool(d["event_steps"]) for d in group)
    return result


def summarize(results, arms, seed, draws=DRAWS):
    """Use identical bootstrap weights across all pre-specified paired contrasts."""
    if not results or draws < 1:
        raise ValueError("Expected paired results and positive draw count")
    keys = sorted(results)
    n = len(keys)
    if any(set(results[k]) != set(arms) for k in keys):
        raise ValueError("Incomplete paired arms")
    means, audit, scores = {}, {}, {}
    for arm in arms:
        rows = [results[k][arm] for k in keys]
        for key, row in zip(keys, rows):
            _scores(row, key, arm)
        values = scores[arm] = np.array([[r[m] for m in OUTCOMES] for r in rows], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite outcomes")
        means[arm] = dict(zip(OUTCOMES, values.mean(axis=0).tolist()))
        audit[arm] = diagnostics(rows)
    contrasts = {}
    rng = np.random.default_rng(seed)
    if n > 1:
        weights = rng.multinomial(n, np.full(n, 1 / n), size=draws) / n
    for left, right in PAIRS:
        if left not in scores or right not in scores:
            continue
        delta = scores[left] - scores[right]
        if n > 1:
            lo, hi = np.quantile(weights @ delta, (0.025, 0.975), axis=0)
        metrics = contrasts[f"{left}-{right}"] = {}
        for j, field in enumerate(OUTCOMES):
            d = delta[:, j]
            metrics[field] = {
                "delta": float(d.mean()),
                "lo": float(lo[j]) if n > 1 else None,
                "hi": float(hi[j]) if n > 1 else None,
            }
            if field in ("success", "oracle_success"):
                metrics[field].update(wins=int((d > 0).sum()), losses=int((d < 0).sum()))
    return {
        "episodes": n,
        "seed": seed,
        "draws": draws,
        "means": means,
        "diagnostics": audit,
        "contrasts": contrasts,
    }
