"""Phase 2.2 progress prompts on the Phase 2.1 single-GPU temporal rollout."""

import argparse
import json
import sys
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from unittest.mock import patch

import phase21_temporal_rollout as temporal
from a14_causal_rollout import check_protocol, write_json
from a14_instruction_counterfactual_probe import ROOT, output_lock, sha256
from phase2_rollout import sample_episodes
from phase2_selection import parse_heads
from phase22_progress_policy import ProgressPolicy, finish_episode, goal_metrics
from phase22_progress_prompt import MODES
from phase22_progress_stats import summarize


def parse_args(argv):
    extra = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    extra.add_argument("--prompt-mode", choices=MODES, default="time")
    extra.add_argument(
        "--baseline-results", type=Path, help="Matched native Phase 2.1 or 2.2 output directory"
    )
    extra.add_argument(
        "--companion-results", type=Path, help="Disjoint arms under the same prompt, e.g. Step A"
    )
    options, remaining = extra.parse_known_args(argv)
    if "-h" in remaining or "--help" in remaining:
        extra.print_help()
    args = temporal.parse_args(remaining)
    vars(args).update(vars(options))
    if args.baseline_results and args.prompt_mode == "native":
        extra.error("Supply --baseline-results on the non-native run")
    return args


@contextmanager
def gpu_runner(args, keys, heads):
    import yaml

    config = yaml.safe_load(args.exp_config.read_text(encoding="utf-8"))
    radius = float(config["habitat"]["task"]["measurements"]["success"]["success_distance"])
    # Phase 2.1 constructs the policy in its single-process rollout, including warmup.
    factory = partial(ProgressPolicy, mode=args.prompt_mode, radius=radius)
    with (
        patch.object(temporal, "TemporalPolicy", factory),
        temporal.gpu_runner(args, keys, heads) as evaluate,
    ):

        def run(key, arm):
            return finish_episode(evaluate(key, arm))

        yield run


def validate_progress(row, mode):
    if row["prompt_mode"] != mode or any(row[k] != v for k, v in goal_metrics(row).items()):
        raise ValueError("Inconsistent prompt or goal audit")
    decisions = row["decisions"]
    added = sum(d["added_text_tokens"] for d in decisions)
    if (
        added != row["added_text_tokens"]
        or (mode == "native" and added)
        or sum(d["executed_block_length"] for d in decisions) != row["steps"]
        or sum(d["action_format_valid"] for d in decisions) / len(decisions)
        != row["action_format_rate"]
        or sum(d["parse_failed"] for d in decisions) != row["parse_failures"]
    ):
        raise ValueError("Inconsistent prompt or action audit")


def order_for(arms, i):
    offset = i % len(arms)
    return tuple(arms[offset:] + arms[:offset])


def read_pair(path, digest, key, order, settings, mode):
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["protocol_sha256"] != digest or record["episode"] != list(key):
        raise ValueError(f"Incorrect episode or protocol in {path}")
    rows = record["arms"]
    temporal.validate_pair(key, rows, order, settings)
    if mode is not None:
        for row in rows.values():
            validate_progress(row, mode)
    return rows


def read_archive(root, spec, keys, settings, mode):
    """Only reuse the requested prefix. Validate the original arm rotation before subsetting."""
    root = root.resolve(strict=True)
    if root.name == "pairs" and not (root / "protocol.json").exists():
        root = root.parent
    path = root / "protocol.json"
    old = json.loads(path.read_text(encoding="utf-8"))
    if old.get("prompt_mode", "native") != mode or old["episodes"][: len(keys)] != spec["episodes"]:
        raise ValueError("Incompatible prompt mode or episode prefix")
    for field in (
        "checkpoint",
        "checkpoint_files",
        "seed",
        "split",
        "scenes_dir",
        "inputs",
        "english_only",
        "attn_implementation",
        "heads",
        "memory",
    ):
        if old[field] != spec[field]:
            raise ValueError(f"Incompatible archived {field}")
    # An original Phase 2.1 run predates the prompt adapter.
    expected = {
        k: v
        for k, v in spec["code"].items()
        if "prompt_mode" in old or not k.startswith("phase22_")
    }
    if old["code"] != expected:
        raise ValueError("Incompatible rollout, controller or model source")
    digest = sha256(path)
    rows = {}
    pair_hashes = []
    for i, key in enumerate(keys):
        pair = root / "pairs" / f"{i:04d}.json"
        rows[key] = read_pair(
            pair, digest, key, order_for(old["arms"], i), settings, old.get("prompt_mode")
        )
        pair_hashes.append(sha256(pair))
    return rows, {"protocol": digest, "pairs": pair_hashes}


def prepare(args, keys, heads):
    spec = temporal.protocol(args, keys, heads)
    spec["code"].update(
        {p.name: sha256(p) for p in Path(__file__).parent.glob("phase22_progress_*.py")}
    )
    spec["prompt_mode"] = args.prompt_mode
    companion, baseline = {}, None
    arms = set(args.arms)
    if args.companion_results:
        companion, spec["companion"] = read_archive(
            args.companion_results, spec, keys, args.settings, args.prompt_mode
        )
        previous = set(companion[keys[0]])
        if arms & previous:
            raise ValueError("Companion must supply disjoint arms")
        arms.update(previous)
    if args.baseline_results:
        baseline, spec["baseline"] = read_archive(
            args.baseline_results, spec, keys, args.settings, "native"
        )
        if not arms <= baseline[keys[0]].keys():
            raise ValueError("Missing native baseline arms")
        if arms.intersection({"T2", "T3"}) and "T1" not in arms:
            raise ValueError("Include T1 or pass --companion-results for prompt interactions")
    spec["summary_arms"] = sorted(arms)
    return spec, companion, baseline


def check_matched(rows):
    for field in ("start_rgb_sha256", "turn_angle", "episode_limit", "panovggt_enabled"):
        if len({r[field] for r in rows}) != 1:
            raise ValueError(f"Different paired {field}")


def run_pairs(args, keys, heads, spec, companion, baseline):
    directory = args.out / "pairs"
    directory.mkdir(exist_ok=True)
    digest = sha256(args.out / "protocol.json")
    paths = [directory / f"{i:04d}.json" for i in range(len(keys))]
    if set(directory.glob("*.json")) - set(paths):
        raise ValueError("Unexpected episode checkpoint")
    results = {}
    with ExitStack() as stack:
        evaluate = None
        for i, (key, path) in enumerate(zip(keys, paths)):
            order = order_for(args.arms, i)
            saved = path.exists()
            if saved:
                rows = read_pair(path, digest, key, order, args.settings, args.prompt_mode)
            else:
                if evaluate is None:
                    evaluate = stack.enter_context(gpu_runner(args, keys, heads))
                rows = {}
                for arm in order:
                    row = rows[arm] = evaluate(key, arm)
                    validate_progress(row, args.prompt_mode)
                    print(
                        f"{i + 1}/{len(keys)} {key} {arm} SR={row['success']:.0f} "
                        f"steps={row['steps']} format={row['action_format_rate']:.1%} "
                        f"in_goal={row['replans_in_goal']}",
                        flush=True,
                    )
                temporal.validate_pair(key, rows, order, args.settings)
            combined = {**companion.get(key, {}), **rows}
            matched = list(combined.values())
            if baseline is not None:
                matched.extend(baseline[key][a] for a in combined)
            check_matched(matched)
            if not saved:
                write_json(path, {"episode": key, "protocol_sha256": digest, "arms": rows})
            results[key] = combined
    report = summarize(results, spec["summary_arms"], args.seed, args.bootstrap_draws, baseline)
    report.update(prompt_mode=args.prompt_mode, run_arms=list(args.arms))
    write_json(args.out / "summary.json", report)
    for arm, m in report["means"].items():
        print(
            f"{arm} SR={m['success']:.2%} SPL={m['spl']:.2%} Oracle-SR={m['oracle_gap']:.2%} "
            f"{m['seconds_per_episode']:.2f} s/ep"
        )
    for group in ("prompt_deltas", "interactions"):
        for name, metrics in report.get(group, {}).items():
            for field in ("success", "spl", "oracle_gap"):
                m = metrics[field]
                interval = (
                    "" if m["lo"] is None else f" [{100 * m['lo']:+.2f},{100 * m['hi']:+.2f}]"
                )
                print(f"{group} {name} {field} {100 * m['delta']:+.2f} pp{interval}")


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    args.dataset = args.dataset.resolve(strict=True)
    args.exp_config = args.exp_config.resolve(strict=True)
    heads = parse_heads(args.heads)
    keys = sample_episodes(args.dataset, args.episodes, args.seed)
    if args.reference_protocol:
        temporal.verify_reference(args.reference, args, keys)
        print("Verified reference sample prefix", len(keys))
    print(args.split, len(keys), args.arms, args.settings, args.prompt_mode, flush=True)
    if args.plan_only and not (args.baseline_results or args.companion_results):
        print("Selected", keys)
        return
    args.checkpoint = args.checkpoint.resolve(strict=True)
    args.scenes_dir = args.scenes_dir.resolve(strict=True)
    spec, companion, baseline = prepare(args, keys, heads)
    if args.plan_only:
        print("Verified archives for", spec["summary_arms"])
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")  # noqa: UP017 - Python 3.10
    args.out = (args.out or ROOT / "VLN_outputs" / f"phase22_{stamp}").resolve()
    print("Output:", args.out, flush=True)
    with output_lock(args.out, resume=args.resume):
        check_protocol(args.out, spec, args.resume)
        run_pairs(args, keys, heads, spec, companion, baseline)
    print("COMPLETE", args.out)


if __name__ == "__main__":
    main()
