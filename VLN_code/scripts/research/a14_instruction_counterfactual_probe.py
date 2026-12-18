"""Probe paired PanoVLN prefills on A14 states (one GPU, one process).

Raw ERP images can be supplied as image_paths in each JSONL row, oldest
selected memory first and current frame last, relative to the manifest.
Otherwise replay the original Habitat episode to the recorded step. Pass
--actions-jsonl for archived result_rank*.jsonl logs or let the native
policy replay with the real instruction. Never step with the control.
"""

import argparse
import csv
import gzip
import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict
from contextlib import ExitStack, closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
from a14_cf_metrics import (
    DRAWS,
    HEADS,
    HORIZONS,
    LAYERS,
    METRICS,
    SLICES,
    Excluded,
    aggregate,
    episode_key,
    geometry,
    measurements,
    rank_heads,
    stratify,
)

ROOT = Path(__file__).resolve().parents[3]
PANO = ROOT / "VLN_code/src/panovln"


def sha256(path):
    result = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def load_episodes(path):
    reader = gzip.open if path.suffix == ".gz" else open
    with reader(path, "rt", encoding="utf-8-sig") as stream:
        data = json.load(stream)
    episodes = {}
    for ep in data["episodes"]:
        key = episode_key(ep["scene_id"], ep["episode_id"])
        if key in episodes:
            raise ValueError(f"Ambiguous scene/episode key {key}")
        instruction = ep.get("instruction", ep)
        text = instruction["instruction_text"].strip()
        if not text:
            raise ValueError(f"Missing instruction for {key}")
        episodes[key] = (text, instruction.get("language"))
    return episodes


def json_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def select_states(path, episodes, limit, seed):
    states, seen, skipped = [], set(), Counter()
    for row in json_rows(path):
        key = episode_key(row["scene_id"], row["episode_id"])
        uid = (*key, str(row["state_id"]))
        if uid in seen:
            raise ValueError(f"Duplicate state {uid}")
        seen.add(uid)
        if key not in episodes:
            raise ValueError(f"Episode {key} missing from --dataset")
        history = int(row["history_images"])
        if history < 0 or history != float(row["history_images"]):
            raise ValueError(f"Invalid history count for {uid}")
        row["history_images"] = history
        try:
            states.append(geometry(row))
        except Excluded as exc:
            skipped[str(exc)] += 1
    if not states:
        raise ValueError(f"No eligible states: {dict(skipped)}")
    return stratify(states, limit, seed), skipped


def select_donors(episodes, keys, mode, seed):
    """One deterministic random donor per episode. Prefer same language, different scene."""
    keys = sorted(set(keys))
    if mode == "empty":
        return dict.fromkeys(keys)
    pool = sorted(episodes)
    rng = random.Random(seed)
    donors = {}
    for key in keys:
        text, lang = episodes[key]
        eligible = [
            k
            for k in pool
            if k[1] != key[1]
            and episodes[k][0].casefold() != text.casefold()
            and (not lang or episodes[k][1] == lang)
        ]
        if not eligible:
            raise ValueError(f"No distinct mismatch donor for {key}")
        donors[key] = rng.choice([k for k in eligible if k[0] != key[0]] or eligible)
    return donors


def frame_span(opts, config):
    ids = opts["input_ids"]
    if ids.ndim != 2 or ids.size(0) != 1 or not opts["attention_mask"].all():
        raise ValueError("Expected one unpadded prompt")
    pos = (ids[0] == config.image_token_id).nonzero().flatten().cpu().numpy()
    spans = np.split(pos, np.flatnonzero(np.diff(pos) != 1) + 1)
    n = int(opts["image_num_images"].item())
    merge = config.vision_config.spatial_merge_size
    grids = [(t, h // merge, w // merge) for t, h, w in opts["image_grid_thw"].tolist()]
    if (
        n < 1
        or int(opts["image_current_index"].item()) != n - 1
        or list(map(len, spans)) != [70] * (n - 1) + [360]
        or grids != [(1, 5, 14)] * (n - 1) + [(1, 12, 30)]
    ):
        raise ValueError(f"Unexpected PanoVLN image layout: {grids}")
    return int(spans[-1][0]), int(spans[-1][-1] + 1), ids.size(1)


def last_query(q, k, mask, scale, span):
    """Recover one row after rotary embedding, including the effective SDPA mask."""
    import torch

    start, end, n = span
    if q.shape[:3] != (1, 16, n) or k.size(0) != 1 or k.size(2) != n or 16 % k.size(1):
        raise ValueError("Expected a full, unpadded prefill with 16 query heads")
    # Group the query heads instead of materializing a 16-head copy of K.
    query = q[0, :, -1].float().reshape(k.size(1), -1, q.size(-1))
    score = torch.bmm(query, k[0].float().transpose(1, 2)).reshape(16, n)
    score *= q.size(-1) ** -0.5 if scale is None else scale
    # The last row of an implicit square causal mask can see all keys.
    if mask is not None:
        if mask.size(-1) != n or mask.size(-2) not in (1, n):
            raise ValueError("Unexpected SDPA mask")
        m = mask[..., -1, :].reshape(-1, n)
        if m.dtype == torch.bool:
            score.masked_fill_(~m, -torch.inf)
        else:
            score += m.float()
    # Conditional softmax is equivalent to renormalizing the frame after
    # full softmax, without underflow when the frame receives little mass.
    return score[:, start:end].softmax(-1).cpu().numpy().astype(float)


@contextmanager
def observe_sdpa(model, functional, span, layers=LAYERS):
    """Scope SDPA interception to one active full-attention block at a time."""
    original = functional.scaled_dot_product_attention
    weights = {}

    def wrap(layer, forward):
        def observe(*a, **kw):
            def sdpa(*args, **kwargs):
                if layer in weights:
                    raise RuntimeError(f"Multiple SDPA calls at layer {layer}")
                q = args[0] if args else kwargs["query"]
                k = args[1] if len(args) > 1 else kwargs["key"]
                mask = kwargs.get("attn_mask", args[3] if len(args) > 3 else None)
                weights[layer] = last_query(q, k, mask, kwargs.get("scale"), span)
                return original(*args, **kwargs)

            with patch.object(functional, "scaled_dot_product_attention", sdpa):
                return forward(*a, **kw)

        return observe

    with ExitStack() as stack:
        for layer in layers:
            attn = model.model.language_model.layers[layer].self_attn
            stack.enter_context(patch.object(attn, "forward", wrap(layer, attn.forward)))
        yield weights
    if set(weights) != set(layers):
        raise RuntimeError(f"Incomplete SDPA coverage: {sorted(weights)}")


def capture(model, inputs):
    """Run a fresh one-token prefill. Do not reuse or mutate a navigation KV cache."""
    import torch

    span = frame_span(inputs, model.config)
    with torch.inference_mode(), observe_sdpa(model, torch.nn.functional, span) as weights:
        model.generate(
            **inputs, max_new_tokens=1, num_beams=1, do_sample=False, disable_compile=True, use_cache=False
        )
    out = np.concatenate([weights[i] for i in LAYERS])
    if out.shape != (128, 360) or not np.isfinite(out).all():
        raise ValueError("Invalid attention tensor")
    return out


def pack(native, agent, text, images, current_rgb):
    import torch

    msg = native.build_eval_messages(text, images)
    prompt = native.build_eval_generation_prompt(agent.processor, msg)
    x = agent.processor(text=[prompt], images=images, return_tensors="pt", padding=True)
    n = len(images)
    geom = native.build_vln_image_geometry_batch(
        n, top_crop_degrees=agent.erp_top_crop_degrees, bottom_crop_degrees=agent.erp_bottom_crop_degrees
    )
    if geom is not None:
        x["image_erp_geometry"] = geom
    x["image_num_images"] = torch.tensor([n])
    x["image_current_index"] = torch.tensor([native.resolve_current_image_index(n)])
    if getattr(agent.model.config, "panovggt_enabled", False):
        x["panovggt_pixel_values"] = native.preprocess_panovggt_current_image(current_rgb).unsqueeze(0)
    return x


def compare(native, agent, frames, text, counterfactual):
    import torch

    images = native.preprocess_vln_eval_images(
        frames, list(range(len(frames))), agent.erp_top_crop_degrees, agent.erp_bottom_crop_degrees
    )
    a, b = [pack(native, agent, t, images, frames[-1]) for t in (text, counterfactual)]
    for name in (
        "pixel_values",
        "image_grid_thw",
        "image_erp_geometry",
        "image_num_images",
        "image_current_index",
        "panovggt_pixel_values",
    ):
        if (name in a or name in b) and not torch.equal(a[name], b[name]):
            raise ValueError(f"Visual input changed: {name}")
    if torch.equal(a["input_ids"], b["input_ids"]):
        raise ValueError("Control prompt identical after tokenization")
    probs = [capture(agent.model, {k: v.to(agent.device) for k, v in x.items()}) for x in (a, b)]
    return probs, (a["input_ids"].size(1), b["input_ids"].size(1))


def archived_frames(state, base):
    from PIL import Image

    paths = state.row["image_paths"]
    if not isinstance(paths, list) or len(paths) != state.row["history_images"] + 1:
        raise ValueError(f"Expected raw history plus current image for {state.row['state_id']}")
    frames = []
    for path in paths:
        with Image.open(base / path) as image:
            frames.append(image.convert("RGB"))
    return frames


def check_pose(row, pose):
    expected = np.asarray(row["rotation_wxyz"], dtype=float)
    actual = np.array([pose.rotation.real, *pose.rotation.imag])
    cosine = abs((expected / np.linalg.norm(expected)) @ (actual / np.linalg.norm(actual)))
    distance = np.linalg.norm(np.asarray(row["position"]) - pose.position)
    degrees = np.degrees(2 * np.arccos(np.clip(cosine, 0, 1)))
    if not (distance <= 0.01 and degrees <= 0.5):
        raise ValueError(
            f"Replay diverged at {row['state_id']} ({distance:.3f} m, {degrees:.2f} deg). "
            "Supply the matching --actions-jsonl or image_paths, not a different trajectory."
        )


def replay_episode(native, env, agent, episode, states, actions):
    """Only the real policy can advance the environment. Check every selected pose."""
    from PIL import Image

    targets = {}
    for state in states:
        step = state.row.get("step")
        if step is None and state.row["history_images"] == 0:
            step = 0  # Native cold start, still subject to position and heading checks.
        if step is None or int(step) != float(step) or int(step) < 0 or int(step) in targets:
            raise ValueError("Replay requires unique zero-based environment step per episode or image_paths")
        targets[int(step)] = state
    agent.reset()
    env.current_episode = episode
    obs = env.reset()
    frames = []
    last = max(targets)
    for step in range(last + 1):
        if env.episode_over:
            raise ValueError(f"Episode ended before step {last}: {episode.episode_id}")
        if actions is not None:
            frames.append(Image.fromarray(obs["rgb"].astype("uint8")).convert("RGB"))
        if step in targets:
            state = targets[step]
            ep = env.current_episode
            if episode_key(ep.scene_id, ep.episode_id) != state.key:
                raise ValueError("Habitat episode differs from manifest")
            check_pose(state.row, env.sim.get_agent_state())
            if actions is None:
                # Native act() appends the current observation. Probe before act().
                frames = agent.rgb_history + [Image.fromarray(obs["rgb"].astype("uint8")).convert("RGB")]
            # Use the exact native 10-image, 100-frame memory policy.
            indices = native.select_vln_eval_image_indices(
                step + 1, agent.max_memory_images, agent.memory_pool_window_frames
            )
            if len(indices) != state.row["history_images"] + 1 or len(frames) != step + 1:
                raise ValueError(f"History length mismatch for {state.row['state_id']}, supply image_paths")
            yield state, [frames[i] for i in indices]
        if step < last:
            if actions is None:
                action = agent.act(obs, env.get_metrics(), episode.episode_id)
            else:
                if step >= len(actions):
                    raise ValueError(f"Missing archived action at step {step}")
                action = {"action": int(actions[step])}
            obs = env.step(action)


def frame_sequences(args, native, agent, states):
    replay = defaultdict(list)
    for state in states:
        if "image_paths" in state.row:
            yield state, archived_frames(state, args.ready_jsonl.parent), "images"
        else:
            replay[state.key].append(state)
    if not replay:
        return
    logs = {}
    for path in args.actions_jsonl:
        for row in json_rows(path):
            key = episode_key(row["scene_id"], row.get("episode_id", row.get("id")))
            if key in replay:
                if key in logs:
                    raise ValueError(f"Duplicate action record for {key}")
                actions = row["executed_action_history"]
                if not isinstance(actions, list):
                    raise ValueError(f"Invalid action history for {key}")
                logs[key] = actions
    if args.actions_jsonl and replay.keys() - logs.keys():
        raise ValueError("Missing selected episodes in --actions-jsonl")
    with habitat_episodes(args, native, replay) as (env, found):
        for key in sorted(replay):
            for state, frames in replay_episode(native, env, agent, found[key], replay[key], logs.get(key)):
                yield state, frames, "actions" if key in logs else "policy"


@contextmanager
def habitat_episodes(args, native, keys):
    """Build the same Habitat environment for archived replay and live evaluation."""
    wanted = set(keys)
    cfg = native.get_config(str(args.exp_config))
    with native.habitat.config.read_write(cfg):
        ds = cfg.habitat.dataset
        ds.split = args.split
        ds.data_path = str(args.dataset)
        if args.scenes_dir:
            ds.scenes_dir = str(args.scenes_dir)
        if "rxr" in ds.type.lower():
            ds.roles = ["guide"]
            ds.languages = ["*"]
        cfg.habitat.simulator.habitat_sim_v0.gpu_device_id = 0
        cfg.habitat.task.measurements.update({"collisions": native.CollisionsMeasurementConfig()})
    dataset = native.habitat.datasets.make_dataset(id_dataset=ds.type, config=ds)
    found = {}
    for ep in dataset.episodes:
        key = episode_key(ep.scene_id, ep.episode_id)
        if key in wanted:
            if key in found:
                raise ValueError(f"Duplicate Habitat episode {key}")
            found[key] = ep
    if wanted - found.keys():
        raise ValueError("Habitat dataset did not load all selected episodes")
    dataset.episodes = [found[k] for k in sorted(wanted)]
    env = native.Env(cfg.habitat, dataset)
    try:
        yield env, found
    finally:
        env.close()


@contextmanager
def output_lock(out, *, resume=False):
    """Atomic output creation also protects non-POSIX hosts and separate nodes."""
    with ExitStack() as stack:
        if os.name == "posix":
            import fcntl

            name = hashlib.sha256(os.fsencode(out.resolve())).hexdigest()
            fd = os.open(f"/tmp/vln-cf-{name}.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            stack.callback(os.close, fd)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            if not out.is_dir():
                raise FileNotFoundError(out)
        else:
            out.mkdir(parents=True, exist_ok=False)
        yield


def write_table(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def write_summary(out, records, seed):
    summary = list(aggregate(records, seed))
    write_table(out / "summary.csv", summary)
    ranking = rank_heads(summary)
    if not ranking:
        print("No joint ranking: both warm_front and warm_turn are required.")
        return
    write_table(out / "ranking.csv", ranking)
    print("Top-15 arc heads (* positive delta and lift > 1 in both warm slices)")
    print("head      front Δ    turn Δ   min lift    score")
    for r in ranking[:15]:
        flag = "*" if r["both_positive_aligned"] else " "
        print(
            f"{flag}L{r['layer']:02d}H{r['head']:02d}  {r['warm_front_delta_inst']:+9.4f}"
            f" {r['warm_turn_delta_inst']:+9.4f} {r['min_lift']:9.3f} {r['score']:+9.4f}"
        )


def probe(args, native, agent, episodes, states, donors):
    records = []
    sequences = frame_sequences(args, native, agent, states)
    with closing(sequences), args.out.joinpath("details.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "scene_id",
                "episode_id",
                "state_id",
                "slices",
                "source",
                "history_images",
                "donor_scene",
                "donor_episode",
                "tokens_orig",
                "tokens_cf",
                "gap_m",
                "deg_085",
                "deg_150",
                "deg_200",
                "horizon",
                "area_frac",
                "layer",
                "head",
                *METRICS,
            ]
        )
        for state, frames, source in sequences:
            donor = donors[state.key]
            text = episodes[state.key][0]
            control = episodes[donor][0] if donor else ""
            (p, q), lengths = compare(native, agent, frames, text, control)
            values = measurements(p, q, state.masks)
            records.append((state, values))
            meta = [
                *state.key,
                state.row["state_id"],
                "|".join(state.slices),
                source,
                len(frames) - 1,
                *(donor or ("", "")),
                *lengths,
                state.gap,
                *state.bearings,
            ]
            for h, horizon in enumerate(HORIZONS):
                area = state.masks[h].mean()
                for i, head in enumerate(HEADS):
                    writer.writerow([*meta, horizon, area, *head, *values[h, i]])
            f.flush()
            print(f"{len(records)}/{len(states)} {state.row['state_id']} {state.slices}", flush=True)
    if len(records) != len(states):
        raise RuntimeError("Incomplete state replay")
    write_summary(args.out, records, args.seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ready-jsonl", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True, help="RxR guide or R2R episode JSON.gz")
    parser.add_argument("--exp-config", type=Path, default=PANO / "config/vln_rxr.yaml")
    parser.add_argument("--scenes-dir", type=Path, help="Override Habitat scenes_dir for replay")
    parser.add_argument("--attn-implementation", choices=("sdpa",), default="sdpa")
    parser.add_argument("--split", default="train", help="Habitat split matching --dataset")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "VLN_data/checkpoints/PanoVLN")
    parser.add_argument(
        "--actions-jsonl",
        type=Path,
        action="append",
        default=[],
        help="Archived baseline actions, repeat once per shard",
    )
    parser.add_argument("--cf-mode", choices=("random_mismatch", "empty"), default="random_mismatch")
    parser.add_argument("--max-states", type=int, default=160)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out", type=Path, help="New directory. Default VLN_outputs/eval/panovln/cf_probe_<UTC>"
    )
    parser.add_argument(
        "--plan-only", action="store_true", help="CPU sampling check without model or outputs"
    )
    args = parser.parse_args()
    if args.max_states <= 0 or not 0 <= args.seed < 2**32:
        parser.error("Need a positive state limit and a uint32 seed")
    args.dataset = args.dataset.resolve(strict=True)
    args.ready_jsonl = args.ready_jsonl.resolve(strict=True)
    args.exp_config = args.exp_config.resolve(strict=True)
    args.actions_jsonl = [p.resolve(strict=True) for p in args.actions_jsonl]
    if args.scenes_dir:
        args.scenes_dir = args.scenes_dir.resolve(strict=True)
    episodes = load_episodes(args.dataset)
    states, skipped = select_states(args.ready_jsonl, episodes, args.max_states, args.seed)
    donors = select_donors(episodes, (s.key for s in states), args.cf_mode, args.seed)
    slices = {g: sum(g in s.slices for s in states) for g in SLICES}
    print(f"Selected {len(states)} states, {len(donors)} episodes. Slices {slices}. Skipped {dict(skipped)}")
    for state in states:
        row = state.row
        if "image_paths" in row:
            if (
                not isinstance(row["image_paths"], list)
                or len(row["image_paths"]) != row["history_images"] + 1
            ):
                parser.error(f"Invalid image_paths for {row['state_id']}")
            for path in row["image_paths"]:
                (args.ready_jsonl.parent / path).resolve(strict=True)
        elif row["history_images"] and row.get("step") is None:
            parser.error(f"Missing step or image_paths for warm state {row['state_id']}")
    if args.plan_only:
        return
    args.checkpoint = args.checkpoint.resolve(strict=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    args.out = (args.out or ROOT / "VLN_outputs/eval/panovln" / f"cf_probe_{stamp}").resolve()
    print("Output:", args.out, flush=True)
    with output_lock(args.out):
        protocol = {
            "seed": args.seed,
            "max_states": args.max_states,
            "cf_mode": args.cf_mode,
            "split": args.split,
            "bootstrap": DRAWS,
            "skipped": dict(skipped),
            "slices": slices,
            "checkpoint": args.checkpoint.name,
            "selected": [[*s.key, s.row["state_id"]] for s in states],
            "inputs": {
                str(p): sha256(p)
                for p in (args.ready_jsonl, args.dataset, args.exp_config, *args.actions_jsonl)
            },
        }
        (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
        # Only the GPU path needs Habitat and the native launcher's working directory.
        with ExitStack() as stack:
            stack.enter_context(patch.object(sys, "path", [str(PANO), str(PANO / "src"), *sys.path]))
            stack.callback(os.chdir, Path.cwd())
            os.chdir(PANO)
            from src.eval import eval as native

            native.seed_all(args.seed)
            agent = native.PanoVLN_Agent(
                str(args.checkpoint),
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
            probe(args, native, agent, episodes, states, donors)
    print("COMPLETE", args.out)


if __name__ == "__main__":
    main()
