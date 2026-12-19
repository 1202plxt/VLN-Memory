"""Paired frozen PanoVLN temporal-memory rollouts on R2R or English RxR (one GPU)."""

import argparse
import hashlib
import json
import os
import sys
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import phase2_rollout
from a14_causal_rollout import check_protocol, write_json
from a14_cf_metrics import DRAWS, LAYERS, episode_key
from a14_instruction_counterfactual_probe import (
    PANO,
    ROOT,
    habitat_episodes,
    output_lock,
    sha256,
)
from phase2_selection import parse_heads
from phase2_stats import _scores
from phase21_temporal_memory import TemporalPolicy
from phase21_temporal_selection import (
    ARMS,
    DEFAULT_SLOTS,
    Settings,
    motion,
    select_history,
    shadow_choices,
)
from phase21_temporal_stats import stop_metrics, summarize


def verify_reference(reference, args, keys):
    if (
        reference["seed"] != args.seed
        or reference["split"] != args.split
        or sha256(args.dataset) not in reference["inputs"].values()
        or reference["episodes"][: len(keys)] != [list(k) for k in keys]
    ):
        raise ValueError("Dataset, seed, split or sampled prefix differs from reference protocol")


def protocol(args, keys, heads):
    # Reuse the Phase 2 input, checkpoint and source fingerprints, replacing its sparse settings.
    base = argparse.Namespace(**vars(args), history_source="replan", b0_replan_history=False)
    spec = phase2_rollout.protocol(base, keys, heads)
    spec["code"].update({p.name: sha256(p) for p in Path(__file__).parent.glob("phase21_*.py")})
    settings = asdict(args.settings)
    settings["slots"] = list(args.settings.slots)
    spec.update(
        arms=list(args.arms),
        bootstrap=args.bootstrap_draws,
        memory=dict(
            **settings,
            history_tokens=70,
            current_tokens=360,
            max_history=args.history_k,
            turn_angle=args.turn_angle,
            yaw_source=args.yaw_source,
            event_score=args.event_score,
        ),
        timing="seconds_per_episode and ms_per_step time synchronized policy.act only. "
        "wall_seconds includes Habitat steps. ms_per_replan times decision calls only.",
        overlap="T3 prefix only. T1 event overlap is T3 event membership in T1 history. "
        "T2 event overlap compares event sets. Empty denominators are null.",
    )
    return spec


def rollout(native, env, agent, episode, key, arm, args, heads, angle, limit, warmup=False):
    native.seed_all(args.seed)
    env.seed(args.seed)
    agent.reset()
    env.current_episode = episode
    obs = env.reset()
    ep = env.current_episode
    if episode_key(ep.scene_id, ep.episode_id) != key:
        raise RuntimeError("Habitat reset to the wrong episode")
    start = hashlib.sha256(obs["rgb"].tobytes()).hexdigest()
    cuda = native.torch.cuda
    cuda.synchronize()
    cuda.reset_peak_memory_stats()
    elapsed = planning = 0.0
    actions = []
    info = env.get_metrics()
    first = 0 if info["oracle_success"] else None
    wall_start = perf_counter()
    with TemporalPolicy(agent, arm, heads, args.settings, angle) as policy:
        while not env.episode_over:
            count = len(policy.records)
            cuda.synchronize()
            before = perf_counter()
            action = policy.act(obs, info, ep.episode_id)
            cuda.synchronize()
            duration = perf_counter() - before
            elapsed += duration
            if warmup:
                return
            if len(policy.records) > count:
                planning += duration
            executed = int(action["action"])
            obs = env.step(action)
            policy.executed(executed)
            actions.append(executed)
            info = env.get_metrics()
            if first is None and info["oracle_success"]:
                first = len(actions)
        audit = policy.audit()
    wall = perf_counter() - wall_start
    agent.finalize_episode()
    row = {k: float(info[k]) for k in ("success", "spl", "distance_to_goal", "oracle_success")}
    row.update(stop_metrics(actions, first, row["success"], row["oracle_success"], limit))
    n = audit["replans"]
    row.update(
        **audit,
        steps=len(actions),
        executed_action_history=actions,
        start_rgb_sha256=start,
        turn_angle=angle,
        episode_limit=limit,
        panovggt_enabled=bool(agent.model._panovggt_enabled()),
        seconds_per_episode=elapsed,
        wall_seconds=wall,
        ms_per_step=1000 * elapsed / len(actions),
        ms_per_replan=1000 * planning / n,
        peak_mb=cuda.max_memory_allocated() / 2**20,
        mean_history_frames=audit["history_slots"] / n,
        mean_history_tokens=audit["history_tokens"] / n,
    )
    return row


@contextmanager
def gpu_runner(args, keys, heads):
    with ExitStack() as stack:
        stack.enter_context(patch.object(sys, "path", [str(PANO), str(PANO / "src"), *sys.path]))
        stack.callback(os.chdir, Path.cwd())
        os.chdir(PANO)
        from src.eval import eval as native

        native.configure_eval_torch_threads()
        native.seed_all(args.seed)
        if native.ATOMIC_ACTION_TO_ID != {"stop": 0, "forward": 1, "left": 2, "right": 3}:
            raise ValueError("Unexpected PanoVLN action mapping")
        env, episodes = stack.enter_context(habitat_episodes(args, native, keys))
        config = getattr(env, "_config", None)
        if config is None or not hasattr(config, "simulator"):
            config = native.get_config(str(args.exp_config)).habitat
        angle = float(config.simulator.turn_angle)
        limit = int(config.environment.max_episode_steps)
        if args.turn_angle != "auto" and args.turn_angle != angle:
            raise ValueError("Turn angle disagrees with Habitat configuration")
        agent = native.PanoVLN_Agent(
            native.validate_eval_model_path(args.checkpoint),
            None,
            str(args.out),
            25,
            angle,
            args.history_k,
            args.window_frames,
            attn_implementation=args.attn_implementation,
            seed=args.seed,
        )
        agent.model.eval().requires_grad_(False)
        cfg = agent.model.config.text_config
        layers = tuple(i for i, kind in enumerate(cfg.layer_types) if kind == "full_attention")
        if (
            cfg._attn_implementation != "sdpa"
            or cfg.num_attention_heads != 16
            or cfg.head_dim != 256
            or layers != LAYERS
        ):
            raise ValueError(
                "Expected PanoVLN Qwen3.5-4B with SDPA and 8 x 16 full-attention heads"
            )

        def evaluate(key, arm, warmup=False):
            return rollout(
                native, env, agent, episodes[key], key, arm, args, heads, angle, limit, warmup
            )

        evaluate(keys[0], args.arms[0], warmup=True)
        yield evaluate


def validate_pair(key, rows, order, settings):
    if tuple(rows) != order or len({r["start_rgb_sha256"] for r in rows.values()}) != 1:
        raise ValueError("Missing arms, incorrect order or inconsistent starting RGB")
    for arm, row in rows.items():
        _scores(row, key, arm)
        actions, records = row["executed_action_history"], row["decisions"]
        slots = sum(d["n_selected"] for d in records)
        if (
            len(actions) != row["steps"]
            or not records
            or records[0]["env_step"] != 0
            or len(records) != row["replans"]
            or row["auxiliary_prefills"] != 0
            or row["history_slots"] != slots
            or row["history_tokens"] != slots * 70
        ):
            raise ValueError("Incorrect trajectory or memory audit")
        stop = stop_metrics(
            actions,
            row["first_reach_step"],
            row["success"],
            row["oracle_success"],
            row["episode_limit"],
        )
        if any(row[k] != v for k, v in stop.items()):
            raise ValueError("Inconsistent stopping audit")
        previous = 0
        for i, d in enumerate(records):
            step = d["env_step"]
            if not previous <= step < len(actions) or (i and previous == step):
                raise ValueError("Invalid planning step")
            yaw, amount = motion(actions[previous:step], row["turn_angle"])
            expected = select_history(arm, step, records[:i], settings, [*d["history_steps"], step])
            expected.update(yaw_delta=yaw, turn_amount=amount)
            if arm == "T3" and settings.shadow:
                expected["shadow"] = shadow_choices(expected, records[:i], settings)
            if any(d[k] != v for k, v in expected.items()):
                raise ValueError("Inconsistent selection audit")
            previous = step


def run_pairs(args, keys, heads):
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
            offset = i % len(args.arms)
            order = args.arms[offset:] + args.arms[:offset]
            if path.exists():
                saved = json.loads(path.read_text(encoding="utf-8"))
                if saved["protocol_sha256"] != digest or saved["episode"] != list(key):
                    raise ValueError(f"Inconsistent episode checkpoint {path}")
                rows = saved["arms"]
                validate_pair(key, rows, order, args.settings)
            else:
                if evaluate is None:
                    evaluate = stack.enter_context(gpu_runner(args, keys, heads))
                rows = {}
                for arm in order:
                    row = rows[arm] = evaluate(key, arm)
                    print(
                        f"{i + 1}/{len(keys)} {key} {arm} SR={row['success']:.0f} "
                        f"steps={row['steps']} {row['seconds_per_episode']:.2f} s/ep",
                        flush=True,
                    )
                validate_pair(key, rows, order, args.settings)
                write_json(path, {"protocol_sha256": digest, "episode": key, "arms": rows})
            results[key] = rows
    report = summarize(results, args.arms, args.seed, args.bootstrap_draws)
    write_json(args.out / "summary.json", report)
    for arm, m in report["means"].items():
        diag = report["diagnostics"][arm]
        print(
            f"{arm} SR={m['success']:.2%} SPL={m['spl']:.2%} Oracle-SR={m['oracle_gap']:.2%} "
            f"trigger={diag['trigger_rate']:.2%} {diag['weighted_ms_per_step']:.1f} ms/step "
            f"{m['seconds_per_episode']:.2f} s/ep peak={diag['max_peak_mb']:.1f} MiB"
        )
    for contrast, metrics in report["contrasts"].items():
        for field in ("success", "spl"):
            m = metrics[field]
            ci = "" if m["lo"] is None else f" [{100 * m['lo']:+.2f}, {100 * m['hi']:+.2f}]"
            print(f"{contrast} {field} {100 * m['delta']:+.2f} pp{ci}")


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attn-implementation", required=True, choices=["sdpa"])
    parser.add_argument("--dataset", type=Path, help="Habitat R2R or RxR guide JSON.gz")
    parser.add_argument("--exp-config", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--scenes-dir", type=Path)
    parser.add_argument("--split", choices=["val_unseen", "train"], default="val_unseen")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--heads", default="tier10", help="tier10, L19/L23/L27 or e.g. L19H10,L23H7"
    )
    parser.add_argument("--arms", default="T0,T1,T2,T3")
    parser.add_argument("--history-k", type=int, default=5)
    parser.add_argument("--window-frames", type=int, default=100)
    for slot in ("coverage", "event", "recent"):
        parser.add_argument(f"--{slot}-slots", default="auto")
    parser.add_argument("--min-event-gap", type=int, default=2)
    parser.add_argument(
        "--context-source",
        choices=["replan", "all"],
        default="replan",
        help="T2/T3 non-event candidate pool. Events always use past replans.",
    )
    parser.add_argument("--event-score", choices=["jsd"], default="jsd")
    parser.add_argument("--yaw-source", choices=["actions"], default="actions")
    parser.add_argument(
        "--turn-angle", default="auto", help="auto or expected Habitat angle in degrees"
    )
    parser.add_argument(
        "--rotation-compensation", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--shadow-selectors", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--bootstrap-draws", type=int, default=DRAWS)
    parser.add_argument(
        "--reference-protocol",
        type=Path,
        help="Reuse omitted input paths from a Phase 2 protocol.json and verify its sample prefix",
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    reference = {}
    if args.reference_protocol:
        reference = json.loads(args.reference_protocol.read_text(encoding="utf-8"))
        for name in reference["inputs"]:
            path = Path(name)
            if path.suffix in (".yml", ".yaml"):
                args.exp_config = args.exp_config or path
            elif path.suffix in (".gz", ".json"):
                args.dataset = args.dataset or path
    if not args.dataset:
        parser.error("Provide --dataset or a Phase 2 --reference-protocol with a dataset path")
    args.exp_config = args.exp_config or PANO / "config/vln_r2r.yaml"
    args.checkpoint = args.checkpoint or Path(
        reference.get("checkpoint", ROOT / "VLN_data/checkpoints/PanoVLN")
    )
    args.scenes_dir = args.scenes_dir or Path(
        reference.get("scenes_dir", ROOT / "VLN_data/panovln/scene")
    )
    args.reference = reference
    args.arms = tuple(a.strip() for a in args.arms.split(","))
    if not set(args.arms) <= set(ARMS) or len(set(args.arms)) != len(args.arms):
        parser.error("Use a comma-separated subset of T0,T1,T2,T3 without repetitions")
    if args.resume and (not args.out or args.plan_only):
        parser.error("Resume requires --out and cannot use --plan-only")
    if not 0 <= args.seed < 2**32 or args.bootstrap_draws < 1:
        parser.error("Expected uint32 seed and positive bootstrap draws")
    try:
        if args.turn_angle != "auto":
            args.turn_angle = float(args.turn_angle)
            motion([], args.turn_angle)
        counts = (args.coverage_slots, args.event_slots, args.recent_slots)
        slots = tuple(
            DEFAULT_SLOTS[args.history_k][i] if v == "auto" else int(v)
            for i, v in enumerate(counts)
        )
        args.settings = Settings(
            slots,
            args.window_frames,
            args.min_event_gap,
            args.context_source,
            args.rotation_compensation,
            args.shadow_selectors,
        )
    except (ValueError, KeyError):
        parser.error("Check angle, window, gap and slots. Automatic budgets are 4,5,6,8,10.")
    if args.history_k != args.settings.k:
        parser.error("Slot counts must sum to --history-k")
    return args


def main(argv=None):
    args = parse_args(argv)
    args.dataset = args.dataset.resolve(strict=True)
    args.exp_config = args.exp_config.resolve(strict=True)
    heads = parse_heads(args.heads)
    keys = phase2_rollout.sample_episodes(args.dataset, args.episodes, args.seed)
    if args.reference_protocol:
        verify_reference(args.reference, args, keys)
        print("Verified reference sample prefix", len(keys))
    print(args.split, len(keys), args.arms, args.settings, flush=True)
    if args.plan_only:
        print("Selected", keys)
        return
    args.checkpoint = args.checkpoint.resolve(strict=True)
    args.scenes_dir = args.scenes_dir.resolve(strict=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")  # noqa: UP017 - Python 3.10
    args.out = (args.out or ROOT / "VLN_outputs" / f"phase21_{stamp}").resolve()
    print("Output:", args.out, flush=True)
    with output_lock(args.out, resume=args.resume):
        check_protocol(args.out, protocol(args, keys, heads), args.resume)
        run_pairs(args, keys, heads)
    print("COMPLETE", args.out)


if __name__ == "__main__":
    main()
