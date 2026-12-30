"""Pod-only CP2 stages."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from flax import serialization

from crashhunter.adversary import cache
from crashhunter.config import cp2_real_config
from crashhunter.data.manifests import load_manifest
from crashhunter.data.womd import scenes
from crashhunter.eval.adversary import evaluate, mine
from crashhunter.eval.calibration import calibrate
from crashhunter.eval.metrics import write_metrics_json
from crashhunter.pipelines import cp1
from crashhunter.planners import bc
from crashhunter.train.cached import fit, tune
from crashhunter.utils.gcp_credentials import cleanup_credentials, setup_credentials
from crashhunter.utils.revision import git_sha

PARAMS = Path("checkpoints/cp2.msgpack")
LOSSES = PARAMS.with_suffix(".losses.json")
TUNING = PARAMS.with_suffix(".tuning.json")
RESULT = Path("results/cp2_adversary.json")
CALIBRATION = Path("outputs/cp2_kinematics.json")
BANK = Path("mining/cp2_bank.npz")
SPLITS = ("training", "validation")


def pack(root, times, log, archive):
    files = (RESULT, CALIBRATION, PARAMS, LOSSES, TUNING, BANK, BANK.with_suffix(".json"))
    pack_files(root, times, log, archive, files, "11-pack")


def pack_files(root, times, log, archive, files, stage):
    start = time.monotonic()
    durations = {
        key: int(value) for key, value in (line.split() for line in times.read_text().splitlines())
    }
    freeze = subprocess.check_output(["uv", "pip", "freeze", "--python", sys.executable], text=True)
    info = dict(
        git_commit=git_sha(),
        pip_freeze=freeze.splitlines(),
        nvidia_smi=subprocess.check_output(["nvidia-smi"], text=True),
        seconds=durations,
    )
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "w:gz") as tar:
        for path in (*files, log, times):
            tar.add(path, recursive=False)
        for split in SPLITS:
            tar.add(root / split / "index.json", arcname=f"cache/{split}/index.json")
        durations[stage] = round(time.monotonic() - start, 3)
        path = log.parent / "run_info.json"
        write_metrics_json(path, info)
        tar.add(path, arcname="run_info.json")


def run_config():
    c = cp2_real_config()
    data = replace(
        c.data,
        data_path=os.getenv("WOMD_ROOT"),
        training_path=os.getenv("WOMD_TRAINING_PATH"),
        validation_path=os.getenv("WOMD_VALIDATION_PATH"),
    )
    return replace(c, data=data)


def make_target(ego, hashes, checkpoint=None):
    planner = None
    target = dict(ego=ego, bc_checkpoint_sha256=None, manifest_sha256=hashes)
    if ego == "bc":
        checkpoint = checkpoint or Path(os.getenv("BC_CHECKPOINT", "/workspace/cp1.msgpack"))
        target["bc_checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        model = bc.load(checkpoint)
        target["bc_spec"] = model["spec"]
        planner = bc.planner(model)
    return planner, target


def run(args):
    root = Path(os.getenv("CP2_CACHE", "/workspace/cache/cp2"))
    trace = root / "validation_trace.npz"
    stage = args.stage
    if stage == "credentials":
        return cp1.run("credentials")
    if stage == "pack":
        return pack(root, *args.paths)
    if stage == "mine":
        return mine(json.loads(RESULT.read_text()), trace, BANK)
    c = run_config()
    data = c.data
    paths = {s: Path("manifests") / f"{s}.json" for s in SPLITS}
    manifests = {s: load_manifest(paths[s], s, data) for s in SPLITS}
    if set(manifests["training"]["scenario_ids"]) & set(manifests["validation"]["scenario_ids"]):
        raise ValueError("Overlapping splits")
    hashes = {s: m["sha256"] for s, m in manifests.items()}
    if stage == "manifests":
        print(hashes)
        return
    if stage == "cache":
        for s in SPLITS:
            index = cache.build(scenes(s, paths[s], data), root / s, hashes[s])
            print(s, index["qualified"], index["reason_counts"])
        return
    indices = {s: json.loads((root / s / "index.json").read_text()) for s in SPLITS}
    for s, index in indices.items():
        if index["manifest_sha256"] != hashes[s] or index["total"] != manifests[s]["count"]:
            raise ValueError("Cache manifest mismatch")
    if stage == "calibrate":
        print(calibrate(root / "validation", CALIBRATION, c))
        return
    planner, target = make_target(args.ego, hashes)
    split = "validation" if stage == "eval" else "training"
    pool = cache.load(root / split, indices[split])
    if stage == "tune":
        report = tune(pool, c, planner, args.seconds, args.max_iterations)
        write_metrics_json(TUNING, dict(target=target, **report))
        return
    tuning = json.loads(TUNING.read_text())
    if tuning["target"] != target:
        raise ValueError("Target changed since tuning")
    c = replace(c, lr=tuning["selected_lr"])
    if stage == "train":
        params, stats = fit(
            pool, np.arange(pool.shape[0]), c, planner, args.seconds, args.max_iterations
        )
        PARAMS.write_bytes(serialization.to_bytes(params))
        write_metrics_json(LOSSES, dict(target=target, lr=c.lr, **stats))
        return
    stats = json.loads(LOSSES.read_text())
    if stats["target"] != target or stats["lr"] != c.lr:
        raise ValueError("Training and evaluation mismatch")
    stats.pop("history")
    for trial in tuning["runs"]:
        trial.pop("history")
    counts = {
        s: {k: v for k, v in index.items() if k not in ("entries", "shards")}
        for s, index in indices.items()
    }
    meta = dict(
        **target,
        git_commit=git_sha(),
        configs=c.to_dict(),
        candidates=counts,
        tuning=tuning,
        training=stats,
    )
    params = serialization.msgpack_restore(PARAMS.read_bytes())
    evaluate(params, pool, indices[split]["entries"], c, planner, meta, RESULT, trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=(
            "credentials",
            "manifests",
            "cache",
            "calibrate",
            "tune",
            "train",
            "eval",
            "mine",
            "pack",
        ),
    )
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--ego", choices=("bc", "idm"), default="bc")
    parser.add_argument("--seconds", type=int)
    parser.add_argument("--max-iterations", type=int, default=100000)
    args = parser.parse_args()
    if args.seconds is None:
        args.seconds = 1500 if args.stage == "tune" else 5400
    stop = threading.Event()
    interval = float(os.getenv("HEARTBEAT_SECONDS", "60"))

    def heartbeat():
        start = time.monotonic()
        while not stop.wait(interval):
            print(
                f"heartbeat stage={args.stage} elapsed={time.monotonic() - start:.0f}", flush=True
            )

    threading.Thread(target=heartbeat, daemon=True).start()
    try:
        execute(args)
    finally:
        stop.set()


def execute(args):
    if args.stage not in ("credentials", "cache"):
        return run(args)
    path = setup_credentials()
    if path is None:
        raise SystemExit("Missing pod credentials")
    try:
        run(args)
    finally:
        cleanup_credentials(path)


if __name__ == "__main__":
    main()
