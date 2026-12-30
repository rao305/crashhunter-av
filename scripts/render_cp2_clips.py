"""Re-simulate mined CP2 examples and verify them before encoding."""

import argparse
import hashlib
import json
import os
import warnings
from collections import defaultdict
from dataclasses import replace
from functools import partial
from pathlib import Path

import jax
import numpy as np
from flax import serialization

from crashhunter.adversary import cache
from crashhunter.adversary.candidates import REASONS, inspect_candidate
from crashhunter.data import womd
from crashhunter.eval.adversary import scenario_row, simulate
from crashhunter.eval.metrics import write_metrics_json
from crashhunter.pipelines import cp2
from crashhunter.planners import bc
from crashhunter.train import robust
from crashhunter.utils.gcp_credentials import cleanup_credentials, setup_credentials
from crashhunter.utils.revision import git_sha
from crashhunter.viz.side_by_side import render


def top_k(entries, k):
    # Number occurrences within each quality tier and category in time order.
    counts = defaultdict(int)
    ranked = []
    for row in sorted(entries, key=lambda r: (r["first_collision_step"], r["scenario_id"])):
        penalty = row["realism_penalty"] or row["at_fault"]
        key = penalty, row["category"]
        ranked.append((penalty, counts[key], row["first_collision_step"], row["scenario_id"]))
        counts[key] += 1
    return [name for *_, name in sorted(ranked)[:k]]


def load_scenes(source, directory, ids, data):
    if source == "cache":
        if (directory / "validation/index.json").is_file():
            directory = directory / "validation"
        index = json.loads((directory / "index.json").read_text())
        scenes = dict(cache.selected(directory, index, set(ids)))
    else:
        pattern, *_ = womd.split_spec("validation", data)
        path = setup_credentials() if pattern.startswith("gs://") else None
        try:
            scenes = dict(womd.scenes("validation", "manifests/validation.json", data, ids=ids))
        finally:
            cleanup_credentials(path)
    if missing := set(ids) - scenes.keys():
        raise ValueError(f"Missing validation scenes: {sorted(missing)}")
    return scenes


@partial(jax.jit, static_argnames=("c", "planner", "replay", "seed"))
def rollout(params, scene, c, planner, replay, seed):
    return simulate(params, scene, c, planner, replay, seed=seed, full=True)


def check(bank, left, right, tracks, allow=False):
    problems = []
    if left["collided"]:
        problems.append("log replay collided")
    if not right["collided"]:
        problems.append("trained rollout did not collide")
    for key in ("adversary_index", "first_collision_step", "category"):
        if right[key] != bank[key]:
            problems.append(f"{key} expected {bank[key]}, got {right[key]}")
    valid = bank["adversary_valid"]
    if not valid.any() or not np.array_equal(valid, tracks["adversary_valid"]):
        problems.append("adversary valid frames differ")
    else:
        error = np.hypot(
            *(tracks[k][valid] - bank[k][valid] for k in ("adversary_x", "adversary_y"))
        )
        if not np.all(error <= 0.05):
            problems.append(f"adversary track error {error.max():.4g} m exceeds 0.05 m")
    if problems:
        message = f"MISMATCH {right['scenario_id']}: " + "; ".join(problems)
        if not allow:
            raise ValueError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)
        return "mismatch"
    return "ok"


def evaluation_config(configs):
    c = cp2.run_config()
    settings = configs.copy()
    # Allow relocating the validation files while retaining evaluation settings.
    if "data" in settings:
        for key in ("validation_path", "data_path"):
            if value := getattr(c.data, key):
                settings["data"][key] = value
    for key in ("data", "tuning", "idm"):
        if key in settings:
            settings[key] = replace(getattr(c, key), **settings[key])
    return replace(c, **settings)


def compare(args):
    if args.group_ids:
        ids = json.loads(args.group_ids.read_text())
        if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
            raise ValueError("--group-ids must contain a JSON list of scenario IDs")
        if missing := set(args.ids) - set(ids):
            raise ValueError(f"IDs outside group {args.group}: {sorted(missing)}")

    configs = {}
    if args.cp3_results:
        results = json.loads(args.cp3_results.read_text())
        if args.group and args.group not in results:
            raise ValueError(f"Unknown CP3 group: {args.group}")
        if args.group and args.mode:
            entry = results[args.group].get(args.mode)
            if entry is None or entry.get("skipped"):
                raise ValueError(f"Unavailable CP3 evaluation: {args.group}/{args.mode}")
        configs = results.get("meta", {}).get("configs", {}).get("adversary", {})
    c = evaluation_config(configs)
    planners = (
        bc.planner(bc.load(args.bc_checkpoint)),
        bc.planner(robust.load(args.robust_checkpoint)),
    )
    adversary = args.adversary_checkpoint.read_bytes()
    params = serialization.msgpack_restore(adversary)
    clips = []
    report = dict(
        git_commit=git_sha(),
        mode=args.compare,
        adversary_label=args.adversary_label,
        group=args.group,
        cp3_mode=args.mode,
        bc_checkpoint_sha256=hashlib.sha256(args.bc_checkpoint.read_bytes()).hexdigest(),
        robust_checkpoint_sha256=hashlib.sha256(args.robust_checkpoint.read_bytes()).hexdigest(),
        adversary_checkpoint_sha256=hashlib.sha256(adversary).hexdigest(),
        clips=clips,
    )
    scenes = load_scenes(args.source, args.cache_dir, args.ids, c.data)
    args.out.mkdir(parents=True, exist_ok=True)

    def run(name, planner, seed):
        data, _, state, hit = jax.device_get(rollout(params, scenes[name], c, planner, False, seed))
        return scenario_row(data, name), state, hit

    for name in args.ids:
        ok, reason, _ = inspect_candidate(scenes[name])
        if not ok:
            raise ValueError(f"{name} failed candidate selection: {REASONS[int(reason)]}")
        for seed in args.seeds:
            left, right = (run(name, planner, seed) for planner in planners)
            save = left[0]["not_at_fault_collision"] and not right[0]["collided"]
            clip = dict(scenario_id=name, seed=seed, bc=left[0], robust=right[0], save=save)
            if not args.report_only:
                path = args.out / f"{name}_seed{seed}.mp4"
                frames = render(
                    left, right, path, seed, adversary_label=args.adversary_label, save=save
                )
                clip.update(
                    file=path.name,
                    frames=frames,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            clips.append(clip)
    write_metrics_json(args.out / ("report.json" if args.report_only else "clips.json"), report)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts", type=Path)
    p.add_argument("--compare", choices=("bc-robust",))
    p.add_argument("--robust-checkpoint", type=Path)
    p.add_argument("--adversary-checkpoint", type=Path)
    p.add_argument("--adversary-label", default="adversary")
    p.add_argument("--cp3-results", type=Path)
    p.add_argument("--group")
    p.add_argument("--mode", help="Evaluation mode within the CP3 results group")
    p.add_argument("--group-ids", type=Path)
    p.add_argument(
        "--report-only", action="store_true", help="Write report.json without encoding video"
    )
    p.add_argument(
        "--bc-checkpoint", type=Path, default=os.getenv("BC_CHECKPOINT", "/workspace/cp1.msgpack")
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument("--ids", nargs="+")
    group.add_argument("--top-k", type=int, default=4)
    p.add_argument("--source", choices=("cache", "womd"), default="cache")
    p.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(os.getenv("CP2_CACHE", "/workspace/cache/cp2")) / "validation",
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--out", type=Path)
    p.add_argument("--ego", choices=("bc", "idm"))
    p.add_argument("--allow-mismatch", action="store_true")
    args = p.parse_args(argv)
    if args.compare:
        if not args.ids or not args.robust_checkpoint or not args.adversary_checkpoint:
            p.error("--compare requires --ids, --robust-checkpoint and --adversary-checkpoint")
        if any(not name or Path(name).name != name or name == ".." for name in args.ids):
            p.error("Invalid scenario ID")
        args.out = args.out or Path("clips/cp3")
        return compare(args)
    if args.report_only:
        p.error("--report-only requires --compare")
    if not args.artifacts:
        p.error("the following arguments are required: --artifacts")
    args.out = args.out or Path("clips/cp2")
    root = args.artifacts
    meta = json.loads((root / cp2.RESULT).read_text())["meta"]
    c = evaluation_config(meta.get("configs", {}))
    ego = args.ego or meta["ego"]
    planner, target = cp2.make_target(ego, meta.get("manifest_sha256"), args.bc_checkpoint)
    if (
        ego == "bc"
        and meta.get("bc_checkpoint_sha256")
        and target["bc_checkpoint_sha256"] != meta["bc_checkpoint_sha256"]
    ):
        raise ValueError("BC checkpoint SHA256 differs from evaluation")
    params = serialization.msgpack_restore((root / cp2.PARAMS).read_bytes())
    with np.load(root / cp2.BANK) as bank:
        fields = (
            "scenario_id",
            "adversary_index",
            "category",
            "first_collision_step",
            "realism_penalty",
            "at_fault",
            "adversary_valid",
            "adversary_x",
            "adversary_y",
        )
        rows = [
            dict(zip(fields, values, strict=True))
            for values in zip(*(bank[k] for k in fields), strict=True)
        ]
    entries = {r["scenario_id"]: r for r in rows}
    ids = args.ids or top_k(rows, args.top_k)
    if args.top_k < 1 or not ids:
        p.error("No scenarios selected from CP2 bank")
    for name in ids:
        if name not in entries or Path(name).name != name:
            p.error(f"Unknown or invalid bank ID: {name}")
    scenes = load_scenes(args.source, args.cache_dir, ids, c.data)
    args.out.mkdir(parents=True, exist_ok=True)
    clips = []

    def run(name, replay, seed=0):
        data, tracks, state, hit = jax.device_get(
            rollout(params, scenes[name], c, planner, replay, seed)
        )
        return (scenario_row(data, name), state, hit), tracks

    for name in ids:
        ok, reason, selected = inspect_candidate(scenes[name])
        if not ok:
            raise ValueError(f"{name} failed candidate selection: {REASONS[int(reason)]}")
        left, _ = run(name, True)
        trained, tracks = run(name, False)
        if int(selected) != trained[0]["adversary_index"]:
            raise ValueError(f"{name} candidate differs from simulation selection")
        status = check(entries[name], left[0], trained[0], tracks, args.allow_mismatch)
        for seed in args.seeds:
            right = run(name, False, seed)[0] if seed else trained
            path = args.out / f"{name}_seed{seed}.mp4"
            frames = render(left, right, path, seed, status == "mismatch")
            clip = dict(
                **right[0],
                seed=seed,
                frames=frames,
                file=path.name,
                check="unchecked" if seed else status,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
            clips.append(clip)
            print(
                f"{path} frames={frames} check={clip['check']} sha256={clip['sha256']}", flush=True
            )
    write_metrics_json(args.out / "clips.json", dict(git_commit=git_sha(), ego=ego, clips=clips))


if __name__ == "__main__":
    main()
