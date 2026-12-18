"""Four paired, live PanoVLN memory rollouts per episode (one GPU, one process).

Use vln_r2r.yaml for R2R, vln_rxr.yaml or vln_rxr_train.yaml for RxR.
All arms navigate independently. Only complete, matched quartets can resume.
"""

import argparse
import hashlib
import json
import os
import random
import sys
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from a14_causal_rollout import check_protocol, write_json
from a14_cf_metrics import LAYERS, episode_key
from a14_instruction_counterfactual_probe import (
    PANO,
    ROOT,
    habitat_episodes,
    load_episodes,
    output_lock,
    sha256,
)
from phase2_selection import parse_heads
from phase2_stats import ARMS, DRAWS, summarize


def sample_episodes(path, count, seed):
    """Sample independently of annotation order; untagged R2R instructions are English."""
    pool = sorted(
        key
        for key, (_, lang) in load_episodes(path).items()
        if not lang or lang.lower().split("-")[0] == "en"
    )
    if not 0 < count <= len(pool):
        raise ValueError(f"Requested {count} episodes from {len(pool)} eligible English episodes")
    random.Random(seed).shuffle(pool)
    return pool[:count]


def protocol(args, keys, heads):
    scripts = Path(__file__).parent
    files = [*sorted(scripts.glob("phase2_*.py")), *sorted(scripts.glob("a14_*.py"))]
    files.extend(
        PANO / "src" / name
        for name in (
            "eval/eval.py",
            "eval/action_policy.py",
            "eval/collision_recovery.py",
            "qwen_vl/modeling_qwen3_5.py",
            "train/data/data.py",
        )
    )
    return {
        "seed": args.seed,
        "split": args.split,
        "episodes": [list(key) for key in keys],
        "arms": list(ARMS),
        "heads": [list(h) for h in heads],
        "attn_implementation": args.attn_implementation,
        "bootstrap": DRAWS,
        "memory": {
            "window_frames": 100,
            "max_history": 10,
            "history_tokens": 70,
            "current_tokens": 360,
            "history_source": args.history_source,
            "b0_replan_history": bool(args.b0_replan_history),
            "selection": "48 salient/random + 22 stratified, row-major full-grid mRoPE",
            "queued_frames": (
                "decision/replan frames cached only (zero auxiliary prefills)"
                if args.history_source == "replan"
                else "single-token causal prefill on all sparse arms"
            ),
            "saliency": "mean of selected heads normalized within current frame at final prompt query",
        },
        "checkpoint": str(args.checkpoint),
        "checkpoint_files": {
            p.name: [p.stat().st_size, p.stat().st_mtime_ns]
            for p in sorted(args.checkpoint.iterdir())
            if p.is_file()
        },
        "scenes_dir": str(args.scenes_dir),
        "inputs": {str(p): sha256(p) for p in (args.dataset, args.exp_config)},
        "code": {p.name: sha256(p) for p in files},
        "english_only": True,
        "timing": "Synchronized policy.act including auxiliary passes, excluding Habitat and warmup",
        "peak_mb": "Peak PyTorch CUDA allocated bytes / 2**20 including model",
    }


def rollout(
    native,
    env,
    agent,
    policy_type,
    episode,
    key,
    arm,
    heads,
    seed,
    *,
    warmup=False,
    history_source="replan",
    b0_replan_history=False,
):
    native.seed_all(seed)
    env.seed(seed)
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
    elapsed = 0.0
    actions = []
    with policy_type(
        native,
        agent,
        arm,
        key,
        heads,
        seed,
        history_source=history_source,
        b0_replan_history=b0_replan_history,
    ) as policy:
        if warmup:
            policy.act(obs, env.get_metrics(), ep.episode_id)
            cuda.synchronize()
            return
        while not env.episode_over:
            info = env.get_metrics()
            cuda.synchronize()
            before = perf_counter()
            action = policy.act(obs, info, ep.episode_id)
            cuda.synchronize()
            elapsed += perf_counter() - before
            actions.append(int(action["action"]))
            obs = env.step(action)
        audit = policy.audit()
    if not actions or audit["replans"] != len(agent.model_generated_actions):
        raise RuntimeError("Incomplete policy coverage")
    info = env.get_metrics()
    agent.finalize_episode()
    row = {k: float(info[k]) for k in ("success", "spl", "distance_to_goal", "oracle_success")}
    row.update(
        panovggt_enabled=bool(agent.model._panovggt_enabled()),
        steps=len(actions),
        executed_action_history=actions,
        start_rgb_sha256=start,
        ms_per_step=elapsed * 1000 / len(actions),
        peak_mb=cuda.max_memory_allocated() / 2**20,
        **audit,
    )
    return row


@contextmanager
def gpu_runner(args, keys, heads):
    """Load lazily so sampling and completed-run recovery need no Habitat or torch."""
    from phase2_memory import MemoryPolicy

    with ExitStack() as stack:
        stack.enter_context(patch.object(sys, "path", [str(PANO), str(PANO / "src"), *sys.path]))
        stack.callback(os.chdir, Path.cwd())
        os.chdir(PANO)
        from src.eval import eval as native

        native.configure_eval_torch_threads()
        native.seed_all(args.seed)
        env, episodes = stack.enter_context(habitat_episodes(args, native, keys))
        agent = native.PanoVLN_Agent(
            native.validate_eval_model_path(args.checkpoint),
            None,
            str(args.out),
            25,
            15,
            10,
            100,
            attn_implementation=args.attn_implementation,
            seed=args.seed,
        )
        agent.model.eval()
        agent.model.requires_grad_(False)
        print(f"Post-merger PanoVGGT enabled: {agent.model._panovggt_enabled()}", flush=True)
        cfg = agent.model.config.text_config
        layers = tuple(i for i, kind in enumerate(cfg.layer_types) if kind == "full_attention")
        if (
            cfg._attn_implementation != "sdpa"
            or cfg.num_attention_heads != 16
            or cfg.head_dim != 256
            or layers != LAYERS
        ):
            raise ValueError("Expected PanoVLN Qwen3.5-4B with SDPA and 8 x 16 full-attention heads")

        def evaluate(key, arm, *, warmup=False):
            return rollout(
                native,
                env,
                agent,
                MemoryPolicy,
                episodes[key],
                key,
                arm,
                heads,
                args.seed,
                warmup=warmup,
                history_source=args.history_source,
                b0_replan_history=args.b0_replan_history,
            )

        # Force lazy PanoVGGT loading before any recorded policy call.
        evaluate(keys[0], ARMS[0], warmup=True)
        yield evaluate


def validate_pair(key, rows, order, history_source="replan"):
    if tuple(rows) != order:
        raise ValueError(f"Missing or misordered memory arms for {key}")
    if len({row["start_rgb_sha256"] for row in rows.values()}) != 1:
        raise ValueError(f"Different starting image at {key}")
    for arm, row in rows.items():
        steps = len(row["executed_action_history"])
        if steps != row["steps"] or not 1 <= row["replans"] <= steps:
            raise ValueError(f"Invalid trajectory for {key} in {arm}")
        slots = row["history_slots"]
        expected_aux = 0 if (arm == ARMS[0] or history_source == "replan") else steps - row["replans"]
        if (
            type(slots) is not int
            or not 0 <= slots <= 10 * row["replans"]
            or row["history_tokens"] != 70 * slots
            or row["auxiliary_prefills"] != expected_aux
        ):
            raise ValueError(f"Invalid memory audit for {key} in {arm}")
    # Apply the same metric checks before saving as on recovery.
    summarize({key: rows}, 0)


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
            offset = i % len(ARMS)
            order = ARMS[offset:] + ARMS[:offset]
            if path.exists():
                saved = json.loads(path.read_text(encoding="utf-8"))
                if saved["protocol_sha256"] != digest or saved["episode"] != list(key):
                    raise ValueError(f"Inconsistent episode checkpoint {path}")
                rows = saved["arms"]
                validate_pair(key, rows, order, args.history_source)
            else:
                if evaluate is None:
                    evaluate = stack.enter_context(gpu_runner(args, keys, heads))
                rows = {}
                for arm in order:
                    row = rows[arm] = evaluate(key, arm)
                    print(
                        f"{i + 1}/{len(keys)} {key} {arm} SR={row['success']:.0f} "
                        f"steps={row['steps']} {row['ms_per_step']:.1f} ms/step",
                        flush=True,
                    )
                validate_pair(key, rows, order, args.history_source)
                write_json(path, {"protocol_sha256": digest, "episode": key, "arms": rows})
            results[key] = rows
    report = summarize(results, args.seed)
    write_json(args.out / "summary.json", report)
    for arm, m in report["means"].items():
        efficiency = report["efficiency"][arm]
        print(
            f"{arm:20} SR={m['success']:.2%} SPL={m['spl']:.2%} "
            f"{efficiency['weighted_ms_per_step']:.1f} ms/step peak={efficiency['max_peak_mb']:.1f} MiB"
        )
    for contrast, metrics in report["contrasts"].items():
        sr = metrics["success"]
        ci = "" if sr["lo"] is None else f" [{100 * sr['lo']:+.2f}, {100 * sr['hi']:+.2f}]"
        print(f"{contrast} SR {100 * sr['delta']:+.2f} pp{ci}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attn-implementation", choices=["sdpa"], required=True)
    parser.add_argument("--dataset", type=Path, required=True, help="Habitat R2R or RxR guide JSON.gz")
    parser.add_argument("--exp-config", type=Path, default=PANO / "config/vln_r2r.yaml")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "VLN_data/checkpoints/PanoVLN")
    parser.add_argument("--scenes-dir", type=Path, default=ROOT / "VLN_data/panovln/scene")
    parser.add_argument("--split", choices=["val_unseen", "train"], default="val_unseen")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--heads",
        default="tier10",
        help="tier10, a Tier-1 layer (L19, L23 or L27), or explicit heads like L19H10,L23H7",
    )
    parser.add_argument(
        "--history-source",
        choices=["replan", "all"],
        default="replan",
        help="replan: cache decision frames only (zero auxiliary prefills); all: legacy per-step auxiliary prefills",
    )
    parser.add_argument(
        "--b0-replan-history",
        action="store_true",
        help="Also restrict B0_native to past replan frames when --history-source replan",
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--resume", action="store_true", help="Continue with the identical protocol and --out"
    )
    parser.add_argument(
        "--plan-only", action="store_true", help="Validate CPU sampling without writing files"
    )
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**32 or (args.resume and (not args.out or args.plan_only)):
        parser.error("Use a uint32 seed and specify --out without --plan-only when resuming")
    args.dataset = args.dataset.resolve(strict=True)
    args.exp_config = args.exp_config.resolve(strict=True)
    heads = parse_heads(args.heads)
    keys = sample_episodes(args.dataset, args.episodes, args.seed)
    print(f"{args.split}: {len(keys)} episodes x {len(ARMS)} memory arms, {len(heads)} heads")
    if args.plan_only:
        print("Selected", keys)
        return
    args.checkpoint = args.checkpoint.resolve(strict=True)
    args.scenes_dir = args.scenes_dir.resolve(strict=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    args.out = (args.out or ROOT / "VLN_outputs" / f"phase2_{stamp}").resolve()
    print("Output:", args.out, flush=True)
    with output_lock(args.out, resume=args.resume):
        check_protocol(args.out, protocol(args, keys, heads), args.resume)
        run_pairs(args, keys, heads)
    print("COMPLETE", args.out)


if __name__ == "__main__":
    main()
