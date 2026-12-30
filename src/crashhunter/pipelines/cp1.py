"""Pod-only CP1 stages."""

import argparse
import os
from pathlib import Path

import tensorflow as tf
from waymax.dataloader.dataloader_utils import generate_sharded_filenames

from crashhunter.config import CP1PlannerConfig, DataConfig
from crashhunter.data.manifests import ensure_gcs, generate_manifest, load_manifest, split_spec
from crashhunter.data.womd import scenes
from crashhunter.eval.baselines import CHECKPOINT, run_validation
from crashhunter.planners import bc
from crashhunter.utils.gcp_credentials import cleanup_credentials, setup_credentials


def run(stage):
    data = DataConfig(
        data_path=os.getenv("WOMD_ROOT"),
        training_path=os.getenv("WOMD_TRAINING_PATH"),
        validation_path=os.getenv("WOMD_VALIDATION_PATH"),
    )
    cfg = CP1PlannerConfig(data=data)
    cache = Path(os.getenv("CP1_CACHE", "/workspace/cache/cp1"))
    training = Path("manifests/training.json")
    if stage != "train":
        ensure_gcs()
    if stage == "credentials":
        for split in (data.train_split, data.val_split):
            pattern, *_ = split_spec(split, data)
            shard = generate_sharded_filenames(pattern)[0]
            try:
                accessible = tf.io.gfile.exists(shard)
            except tf.errors.OpError:
                accessible = False
            print(shard, accessible, flush=True)
            if not accessible:
                raise RuntimeError(
                    f"Cannot access first {split} shard. Check path and read permissions."
                )
    elif stage == "manifests":
        manifests = []
        for split in (data.train_split, data.val_split):
            path = Path("manifests") / f"{split}.json"
            fn = load_manifest if path.exists() and path.stat().st_size else generate_manifest
            m = fn(path, split, data)
            manifests.append(set(m["scenario_ids"]))
            print(split, m["count"], m["sha256"])
        if manifests[0] & manifests[1]:
            raise ValueError("Overlapping splits")
    elif stage == "cache":
        bc.build_cache(scenes(data.train_split, training, data), cache, cfg)
    elif stage == "train":
        bc.train(cache, CHECKPOINT, cfg)
    elif stage == "eval":
        run_validation(cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["credentials", "manifests", "cache", "train", "eval"])
    args = parser.parse_args()
    path = setup_credentials()
    if path is None:
        raise SystemExit("Missing GOOGLE_APPLICATION_CREDENTIALS_JSON")
    try:
        run(args.stage)
    finally:
        cleanup_credentials(path)


if __name__ == "__main__":
    main()
