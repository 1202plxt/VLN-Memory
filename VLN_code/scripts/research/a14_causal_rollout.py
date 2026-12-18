"""Paired closed-loop zero_current_v on frozen PanoVLN, one GPU and one process.

The A12 log provides the episode pool and a baseline reproducibility check.
No archived action is ever sent to Habitat. Exclude the discovery episodes
with --exclude-protocol pointing to the random_mismatch probe protocol.json.
"""

import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from a14_causal_stats import METRICS, summarize
from a14_cf_metrics import DRAWS, LAYERS, episode_key
from a14_instruction_counterfactual_probe import (
    PANO,
    ROOT,
    habitat_episodes,
    json_rows,
    load_episodes,
    output_lock,
    sha256,
)
from a14_zero_current_v import intervene

CORE = ((19, 10), (23, 7), (27, 15))
STATIC = ((15, 11), (15, 8), (15, 1))
TIER1 = CORE + ((23, 6), (23, 11), (19, 12), (27, 11), (23, 14), (19, 4), (27, 8))
RESERVED = set(TIER1 + STATIC + ((19, 2), (23, 9), (27, 1)))


def panels(panel, random_sets, seed):
    """Freeze random heads across episodes, matching target counts within each layer."""
    target = {"core3": CORE, "tier10": TIER1}[panel]
    arms = {"baseline": (), "target": target}
    if panel == "core3":
        arms["static"] = STATIC
    counts = Counter(layer for layer, _ in target)
    rng = random.Random(f"a14-controls-{seed}")
    # Sample without replacement within each layer/arm. Across arms use
    # disjoint heads until a layer runs out (11 L23 candidates for 3 x 4).
    pools = {}
    for layer in counts:
        pool = [(layer, h) for h in range(16) if (layer, h) not in RESERVED]
        rng.shuffle(pool)
        pools[layer] = pool
    for i in range(random_sets):
        heads = []
        for layer, n in counts.items():
            pool = pools[layer]
            heads.extend(pool[:n])
            pools[layer] = pool[n:] + pool[:n]
        arms[f"random_{i + 1}"] = tuple(heads)
    return arms


def sample_archive(path, exclude_protocol, count, seed):
    actions = {}
    for row in json_rows(path):
        eid = row.get("episode_id", row.get("id"))
        if eid is None or not row.get("scene_id"):
            raise ValueError("Missing scene or episode ID in A12 archive")
        key = episode_key(row["scene_id"], eid)
        if not all(key) or key in actions:
            raise ValueError(f"Duplicate or empty A12 key: {key}")
        seq = row.get("executed_action_history")
        if not isinstance(seq, list) or not seq or any(type(x) is not int or x not in range(4) for x in seq):
            raise ValueError(f"Invalid A12 actions for {key}")
        actions[key] = seq
    excluded = set()
    if exclude_protocol:
        discovery = json.loads(exclude_protocol.read_text(encoding="utf-8"))
        if discovery.get("cf_mode") != "random_mismatch" or not discovery.get("selected"):
            raise ValueError("Expected a random_mismatch discovery protocol with selected states")
        excluded = {episode_key(s, e) for s, e, _ in discovery["selected"]}
        if excluded - actions.keys():
            raise ValueError("Discovery protocol and A12 archive do not cover the same pool")
    eligible = sorted(actions.keys() - excluded)
    if not 0 < count <= len(eligible):
        raise ValueError(f"Requested {count} episodes from {len(eligible)} eligible")
    # Prefix stability lets a smoke run exercise the first members of the full run.
    random.Random(seed).shuffle(eligible)
    selected = sorted(eligible[:count])
    print(f"A12 {len(actions)}, excluded {len(excluded)}, eligible {len(eligible)}, selected {count}")
    return {key: actions[key] for key in selected}


def rollout(native, env, agent, episode, key, heads, seed):
    """Fresh native policy, memory, controller and simulator state for every arm."""
    native.seed_all(seed)
    env.seed(seed)
    agent.reset()
    env.current_episode = episode
    obs = env.reset()
    ep = env.current_episode
    if episode_key(ep.scene_id, ep.episode_id) != key:
        raise RuntimeError("Habitat reset to the wrong episode")
    start = hashlib.sha256(obs["rgb"].tobytes()).hexdigest()
    actions = []
    with intervene(agent.model, native.torch.nn.functional, heads) as audit:
        while not env.episode_over:
            action = agent.act(obs, env.get_metrics(), ep.episode_id)
            actions.append(int(action["action"]))
            obs = env.step(action)
    info = env.get_metrics()
    agent.finalize_episode()
    if audit["replans"] != len(agent.model_generated_actions):
        raise RuntimeError("Some replans bypassed the generation wrapper")
    row = {name: float(info[name]) for name in METRICS if name != "steps"}
    row.update(steps=len(actions), executed_action_history=actions, start_rgb_sha256=start, **audit)
    return row


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def verify_pair(key, arms, rows):
    """Require identical starts and complete intervention logs, also after resume."""
    for arm, heads in arms.items():
        row = rows[arm]
        if row["start_rgb_sha256"] != rows["baseline"]["start_rgb_sha256"]:
            raise RuntimeError(f"Different starting image at {key} in {arm}")
        steps = len(row["executed_action_history"])
        if steps != row["steps"] or not 1 <= row["replans"] <= steps:
            raise ValueError(f"Invalid trajectory at {key} in {arm}")
        tokens = row["generated_tokens"]
        expected = {str(layer): tokens for layer, _ in heads}
        if tokens < row["replans"] or {str(k): v for k, v in row["sdpa_calls"].items()} != expected:
            raise ValueError(f"Invalid SDPA coverage at {key} in {arm}")


def run_pairs(out, archive, arms, seed, evaluate):
    """Atomic checkpoints contain all arms of one episode, never partial pairs."""
    directory = out / "pairs"
    directory.mkdir(exist_ok=True)
    results = {}
    for i, (key, reference) in enumerate(archive.items()):
        path = directory / f"{i:04d}.json"
        completed = path.exists()
        if completed:
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved["episode"] != list(key) or set(saved["arms"]) != set(arms):
                raise ValueError(f"Inconsistent checkpoint {path}")
            rows = saved["arms"]
        else:
            rows = {}
            for arm, heads in arms.items():
                row = evaluate(key, heads)
                if rows and row["start_rgb_sha256"] != rows["baseline"]["start_rgb_sha256"]:
                    raise RuntimeError(f"Different starting image at {key} in {arm}")
                rows[arm] = row
                print(
                    f"{i + 1}/{len(archive)} {key} {arm} SR={row['success']:.0f} steps={row['steps']}",
                    flush=True,
                )
        verify_pair(key, arms, rows)
        rows["baseline"]["matches_archive"] = rows["baseline"]["executed_action_history"] == reference
        if not completed:
            write_json(path, {"episode": key, "arms": rows})
        results[key] = rows
    report = summarize(results, arms, seed)
    report["baseline_action_matches"] = sum(r["baseline"]["matches_archive"] for r in results.values())
    # Compare only the first action and whole-sequence equality. After the
    # first divergence, later actions are responses to different observations.
    report["action_changes_vs_baseline"] = {}
    for arm in arms:
        if arm == "baseline":
            continue
        changes = [
            (r["baseline"]["executed_action_history"], r[arm]["executed_action_history"])
            for r in results.values()
        ]
        report["action_changes_vs_baseline"][arm] = {
            "first_action_count": sum(a[0] != b[0] for a, b in changes),
            "any_action_count": sum(a != b for a, b in changes),
        }
    write_json(out / "summary.json", report)
    print(f"Exact baseline action matches: {report['baseline_action_matches']}/{len(results)}")
    for name, values in report["means"].items():
        print(f"{name:20} SR={values['success']:.2%} SPL={values['spl']:.2%}")
    for name, metrics in report["contrasts"].items():
        sr = metrics["success"]
        ci = "" if sr["lo"] is None else f" [{100 * sr['lo']:+.2f}, {100 * sr['hi']:+.2f}]"
        print(f"{name:30} SR {100 * sr['delta']:+.2f} pp{ci}")
    return report


def protocol(args, archive, arms):
    scripts = Path(__file__).parent
    paths = [args.dataset, args.exp_config, args.actions_jsonl]
    if args.exclude_protocol:
        paths.append(args.exclude_protocol)
    files = list(sorted(scripts.glob("a14_*.py"))) + [
        PANO / "src" / name
        for name in (
            "eval/eval.py",
            "eval/action_policy.py",
            "eval/collision_recovery.py",
            "qwen_vl/modeling_qwen3_5.py",
            "train/data/data.py",
        )
    ]
    return {
        "intervention": "zero_current_v",
        "exclude_protocol": str(args.exclude_protocol) if args.exclude_protocol else None,
        "attn_implementation": args.attn_implementation,
        "seed": args.seed,
        "split": args.split,
        "panel": args.panel,
        "bootstrap": DRAWS,
        "checkpoint": str(args.checkpoint),
        "checkpoint_files": {
            p.name: [p.stat().st_size, p.stat().st_mtime_ns]
            for p in sorted(args.checkpoint.iterdir())
            if p.is_file()
        },
        "scenes_dir": str(args.scenes_dir),
        "inputs": {str(p): sha256(p) for p in paths},
        "code": {p.name: sha256(p) for p in files},
        "arms": {arm: [list(h) for h in heads] for arm, heads in arms.items()},
        "episodes": [list(key) for key in archive],
    }


def check_protocol(out, spec, resume):
    path = out / "protocol.json"
    if resume:
        if json.loads(path.read_text(encoding="utf-8")) != spec:
            raise ValueError("Run protocol changed. Use a new --out.")
    else:
        write_json(path, spec)


def run_gpu(args, archive, arms):
    with ExitStack() as stack:
        stack.enter_context(patch.object(sys, "path", [str(PANO), str(PANO / "src"), *sys.path]))
        stack.callback(os.chdir, Path.cwd())
        os.chdir(PANO)
        from src.eval import eval as native

        native.configure_eval_torch_threads()
        native.seed_all(args.seed)
        env, episodes = stack.enter_context(habitat_episodes(args, native, archive))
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
        config = agent.model.config.text_config
        layers = tuple(i for i, kind in enumerate(config.layer_types) if kind == "full_attention")
        if (
            config._attn_implementation != "sdpa"
            or config.num_attention_heads != 16
            or config.head_dim != 256
            or layers != LAYERS
        ):
            raise ValueError("Expected PanoVLN Qwen3.5-4B with SDPA and 8 x 16 full-attention heads")

        def evaluate(key, heads):
            return rollout(native, env, agent, episodes[key], key, heads, args.seed)

        run_pairs(args.out, archive, arms, args.seed, evaluate)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attn-implementation", choices=["sdpa"], required=True)
    parser.add_argument("--actions-jsonl", type=Path, required=True, help="Exact A12 episode pool")
    exclusion = parser.add_mutually_exclusive_group(required=True)
    exclusion.add_argument("--exclude-protocol", type=Path, help="CF discovery protocol.json")
    exclusion.add_argument("--allow-discovery-overlap", action="store_true", help="Exploratory runs only")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--exp-config", type=Path, default=PANO / "config/vln_rxr_train.yaml")
    parser.add_argument("--scenes-dir", type=Path, default=ROOT / "VLN_data/panovln/scene")
    parser.add_argument("--split", default="train")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "VLN_data/checkpoints/PanoVLN")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--panel", choices=["core3", "tier10"], default="core3")
    parser.add_argument("--random-sets", type=int, choices=[1, 2, 3], default=3)
    parser.add_argument("--plan-only", action="store_true", help="Validate sample against annotations on CPU")
    parser.add_argument("--out", type=Path, help="New directory under VLN_outputs by default")
    parser.add_argument(
        "--resume", action="store_true", help="Reuse completed pairs with an identical protocol"
    )
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**32 or (args.resume and not args.out):
        parser.error("Use a uint32 seed and specify --out when resuming")
    for name in ("dataset", "exp_config", "actions_jsonl", "exclude_protocol"):
        if path := getattr(args, name):
            setattr(args, name, path.resolve(strict=True))
    archive = sample_archive(args.actions_jsonl, args.exclude_protocol, args.episodes, args.seed)
    arms = panels(args.panel, args.random_sets, args.seed)
    for arm, heads in arms.items():
        print(arm, " ".join(f"L{layer}H{head}" for layer, head in heads) or "native")
    if args.plan_only:
        missing = archive.keys() - load_episodes(args.dataset).keys()
        if missing:
            parser.error(f"Missing selected episodes in dataset: {sorted(missing)[:3]}")
        print(f"Validated {len(archive)} episodes x {len(arms)} arms")
        return
    args.checkpoint = args.checkpoint.resolve(strict=True)
    args.scenes_dir = args.scenes_dir.resolve(strict=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    args.out = (args.out or ROOT / "VLN_outputs" / f"causal_{args.panel}_{stamp}").resolve()
    print("Output:", args.out, flush=True)
    with output_lock(args.out, resume=args.resume):
        check_protocol(args.out, protocol(args, archive, arms), args.resume)
        run_gpu(args, archive, arms)
    print("COMPLETE", args.out)


if __name__ == "__main__":
    main()
