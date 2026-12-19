"""Episode-equal statistics for prompts and their interactions with memory selection."""

import numpy as np
import phase21_temporal_stats as temporal

PROMPT_FIELDS = (
    "action_format_rate",
    "parse_failures",
    "added_text_tokens",
    "replans_in_goal",
    "reach_without_replan",
    "leave_goal_before_replan",
)


def diagnostics(rows):
    decisions = [d for r in rows for d in r["decisions"]]
    reached = [r for r in rows if r["first_reach_step"] is not None]
    misses = [r for r in reached if not r["success"]]
    return {
        "reached": len(reached),
        "reach_without_replan_count": sum(r["reach_without_replan"] for r in reached),
        "leave_goal_before_replan_count": sum(r["leave_goal_before_replan"] for r in reached),
        "reached_failures": len(misses),
        "failed_without_replan_count": sum(r["reach_without_replan"] for r in misses),
        "failed_with_replan_count": sum(r["replans_in_goal"] > 0 for r in misses),
        "mean_first_reach_to_replan": temporal.mean(r["first_reach_to_replan"] for r in reached),
        "format_rate_per_decision": temporal.mean(d["action_format_valid"] for d in decisions),
        "mean_added_tokens_per_decision": temporal.mean(d["added_text_tokens"] for d in decisions),
        "stop_commit_rate": temporal.mean(d["stop_commit_position"] is not None for d in decisions),
        "stop_prediction_rate": temporal.mean(
            d["first_stop_position"] is not None for d in decisions
        ),
        **{
            "mean_" + field: temporal.mean(d[field] for d in decisions)
            for field in (
                "first_stop_probability",
                "first_stop_position",
                "stop_commit_position",
                "executed_block_length",
                "planned_horizon",
                "mean_action_uncertainty",
            )
        },
    }


def estimate(matrix, fields, weights, label):
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite episode measurements")
    if weights is not None:
        lo, hi = np.quantile(weights @ matrix, [0.025, 0.975], axis=0)
    return {
        field: {
            label: float(value),
            "lo": float(lo[i]) if weights is not None else None,
            "hi": float(hi[i]) if weights is not None else None,
        }
        for i, (field, value) in enumerate(zip(fields, matrix.mean(axis=0)))
    }


def summarize(results, arms, seed, draws=5000, baseline=None):
    """Difference within each episode first, then bootstrap the shared episode indices."""
    report = temporal.summarize(results, arms, seed, draws)
    keys = sorted(results)
    n = len(keys)
    weights = None
    if n > 1:
        weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=draws) / n
    fields = temporal.OUTCOMES + PROMPT_FIELDS
    report["mean_ci"] = {}
    values = {}
    for arm in arms:
        rows = [results[k][arm] for k in keys]
        matrix = np.array([[r[m] for m in fields] for r in rows], dtype=float)
        values[arm] = matrix
        report["diagnostics"][arm].update(diagnostics(rows))
        report["means"][arm].update(zip(fields, matrix.mean(axis=0).tolist()))
        report["mean_ci"][arm] = estimate(matrix, fields, weights, "mean")
    if baseline is None:
        return report
    if set(keys) != set(baseline) or any(not set(arms) <= baseline[k].keys() for k in keys):
        raise ValueError("Missing matched native episodes or arms")
    # Phase 2.1 did not log goal opportunities. Never impute those outcomes.
    if any("prompt_mode" not in baseline[k][a] for k in keys for a in arms):
        fields = temporal.OUTCOMES
    report.update(native_means={}, prompt_deltas={}, interactions={})
    deltas = {}
    for arm in arms:
        native = np.array([[baseline[k][arm][m] for m in fields] for k in keys], dtype=float)
        report["native_means"][arm] = dict(zip(fields, native.mean(axis=0).tolist()))
        deltas[arm] = values[arm][:, : len(fields)] - native
        report["prompt_deltas"][arm] = estimate(deltas[arm], fields, weights, "delta")
    for arm in ("T2", "T3"):
        if arm in deltas and "T1" in deltas:
            report["interactions"][f"I_{arm}_T1"] = estimate(
                deltas[arm] - deltas["T1"], fields, weights, "delta"
            )
    return report
