"""GPU pod stages for robust ego training and paired evaluation."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import jax
import numpy as np
from flax import serialization

from crashhunter.adversary import cache
from crashhunter.config import CP3Config
from crashhunter.data.manifests import load_manifest
from crashhunter.data.womd import scenes
from crashhunter.eval import runner
from crashhunter.eval.cp2_bank import read_bank
from crashhunter.eval.metrics import write_metrics_json
from crashhunter.pipelines import cp2
from crashhunter.planners import bc
from crashhunter.train import cached, robust
from crashhunter.utils.revision import git_sha

EGO = Path("checkpoints/cp3.msgpack")
ADV = Path("checkpoints/cp3_adversary.msgpack")
RESULT = Path("results/cp3_robust.json")


def pack(root, times, log, archive):
    files = (RESULT, EGO, EGO.with_suffix(".losses.json"))
    if run_config().adv_retrain_seconds:
        files += (ADV, ADV.with_suffix(".losses.json"))
    cp2.pack_files(root, times, log, archive, files, "9-pack")


def index_for(root, split, data, build):
    directory = root / split
    path = directory / "index.json"
    source = Path("manifests") / f"{split}.json"
    manifest = load_manifest(source, split, data)
    full = split == "validation"
    try:
        index = json.loads(path.read_text())
        entries = index["entries"]
        ids = {e["scenario_id"] for e in entries}
        if (
            index["manifest_sha256"] == manifest["sha256"]
            and index["total"] == manifest["count"]
            and ids <= set(manifest["scenario_ids"])
            and len(ids) == len(entries)
            and (full or len(entries) == index["qualified"])
            and all("adversary_index" in e for e in entries)
            and (
                not full
                or (len(ids) == manifest["count"] and all("candidate" in e for e in entries))
            )
            and sum(e.get("candidate", True) for e in entries) == index["qualified"] > 0
            and index["shards"]
            and all((directory / name).stat().st_size for name in index["shards"])
        ):
            return index
    except (FileNotFoundError, KeyError, TypeError, json.JSONDecodeError):
        pass
    if not build:
        raise ValueError(f"Invalid {split} cache")
    path.unlink(missing_ok=True)
    return cache.build(scenes(split, source, data), directory, manifest["sha256"], keep_all=full)


def replay_pool(directory, index, arrays, live=False):
    names = arrays["scenario_id"].tolist()
    lookup = {name: i for i, name in enumerate(names)}
    slots = {e["scenario_id"]: e["adversary_index"] for e in index["entries"]}
    rows = []
    for name, scene in cache.selected(directory, index, lookup):
        j = lookup[name]
        slot = int(arrays["adversary_index"][j])
        if slot != slots[name] or scene.object_metadata.ids[slot] != arrays["adversary_id"][j]:
            raise ValueError("Bank vehicle mismatch")
        rows.append(
            scene if live else robust.bank_scene(scene, slot, {k: v[j] for k, v in arrays.items()})
        )
    if not rows or len(rows) != len(names):
        raise ValueError("Missing bank scenes")
    return jax.tree.map(lambda *x: np.stack(x), *rows)


def run_config(data=CP3Config.data):
    defaults = CP3Config()

    def number(field, low, high=math.inf):
        key = "CP3_" + field.upper()
        default = getattr(defaults, field)
        try:
            value = type(default)(os.getenv(key, default))
            if math.isfinite(value) and low <= value <= high:
                return value
        except (ValueError, OverflowError):
            pass
        raise ValueError(f"{key} must be a finite {type(default).__name__} in [{low}, {high}]")

    live = os.getenv("CP3_BANK_LIVE", "0")
    if live not in ("0", "1"):
        raise ValueError("CP3_BANK_LIVE must be 0 or 1")
    return CP3Config(
        data=data,
        train_seconds=number("train_seconds", 1),
        adv_retrain_seconds=number("adv_retrain_seconds", 0),
        kl_coef=number("kl_coef", 0),
        sigma0=number("sigma0", math.exp(-4), math.e),
        lr=number("lr", math.nextafter(0, 1)),
        bank_fraction=number("bank_fraction", 0, 1),
        adv_fraction=number("adv_fraction", 0, 1),
        bank_live=live == "1",
    )


def run(args):
    stage = args.stage
    root = Path(os.getenv("CP3_CACHE", "/workspace/cache/cp3"))
    if stage == "pack":
        return pack(root, *args.paths)
    if stage in ("credentials", "manifests"):
        return cp2.execute(args)
    a = cp2.run_config()
    c = run_config(a.data)
    if stage == "retrain" and not c.adv_retrain_seconds:
        print("Skipping adversary retrain")
        return
    indices = {s: index_for(root, s, a.data, stage == "cache") for s in cp2.SPLITS}
    if stage == "cache":
        print({s: i["qualified"] for s, i in indices.items()})
        return
    paths = {k: Path(os.environ[k]) for k in ("BC_CHECKPOINT", "ADV_CHECKPOINT", "CP3_BANK")}
    paths["bank_json"] = paths["CP3_BANK"].with_suffix(".json")
    holdout = set()
    if path := os.getenv("CP3_HOLDOUT_BANK"):
        paths["CP3_HOLDOUT_BANK"] = Path(path)
        names = json.loads(Path(path).read_text())
        if (
            not isinstance(names, list)
            or not names
            or not all(isinstance(x, str) for x in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError("CP3_HOLDOUT_BANK requires a nonempty list of unique IDs")
        holdout = set(names)
    hashes = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in paths.items()}
    hashes.update({s: i["manifest_sha256"] for s, i in indices.items()})
    _, arrays = read_bank(paths["CP3_BANK"])
    ids = set(arrays["scenario_id"].tolist())
    val = indices["validation"]
    runner.split(val["entries"], ids, holdout)
    if not ids or len(ids) != len(arrays["scenario_id"]) or arrays["realism_penalty"].any():
        raise ValueError("Expected unique filtered bank")
    checkpoint = bc.load(paths["BC_CHECKPOINT"])
    frozen = serialization.msgpack_restore(paths["ADV_CHECKPOINT"].read_bytes())
    split = "validation" if stage == "eval" else "training"
    pool = cache.load(root / split, indices[split])
    target = dict(input_sha256=hashes, configs=dict(ego=c.to_dict(), adversary=a.to_dict()))
    if stage == "train":
        bank = replay_pool(root / "validation", val, arrays, c.bank_live)
        params, stats = robust.fit(pool, bank, checkpoint, frozen, c, a)
        robust.save(EGO, params, checkpoint["spec"])
        write_metrics_json(EGO.with_suffix(".losses.json"), dict(target=target, **stats))
        return

    def timing(path):
        stats = json.loads(path.with_suffix(".losses.json").read_text())
        if stats["target"] != target:
            raise ValueError("CP3 inputs changed")
        return stats["wall_seconds"]

    train_seconds = timing(EGO)
    planner = bc.planner(robust.load(EGO))
    if stage == "retrain":
        params, stats = cached.fit(
            pool,
            np.arange(pool.shape[0]),
            a,
            planner,
            c.adv_retrain_seconds,
            100000,
            initial=frozen,
        )
        ADV.write_bytes(serialization.to_bytes(params))
        write_metrics_json(ADV.with_suffix(".losses.json"), dict(target=target, **stats))
        return
    meta = dict(
        **target,
        git_commit=git_sha(),
        train_wall_seconds=train_seconds,
        retrain_wall_seconds=timing(ADV) if c.adv_retrain_seconds else 0,
    )
    runner.evaluate(
        pool,
        val["entries"],
        ids,
        dict(bc=bc.planner(checkpoint), robust=planner),
        frozen,
        serialization.msgpack_restore(ADV.read_bytes()) if c.adv_retrain_seconds else None,
        c,
        a,
        meta,
        RESULT,
        holdout,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("credentials", "manifests", "cache", "train", "retrain", "eval", "pack")
    )
    parser.add_argument("paths", nargs="*", type=Path)
    args = parser.parse_args()
    if args.stage == "cache":
        path = cp2.setup_credentials()
        if path is None:
            raise SystemExit("Missing pod credentials")
        try:
            run(args)
        finally:
            cp2.cleanup_credentials(path)
    else:
        run(args)


if __name__ == "__main__":
    main()
