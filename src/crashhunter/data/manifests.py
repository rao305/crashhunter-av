"""Deterministic WOMD subsets. No data access on import."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import tensorflow as tf
from waymax.dataloader.dataloader_utils import generate_sharded_filenames

from crashhunter.config import DataConfig

tf.config.set_visible_devices([], "GPU")
DEFAULT_DATA = DataConfig()
DATASET = "womd_v1_3_0"
RULE = "default_rng permutation, sorted initial prefix, RNG overflow, first K in record order"


def ensure_gcs():
    if "gs" not in tf.io.gfile.get_registered_schemes():
        raise RuntimeError(
            "TensorFlow lacks the gs filesystem. Use a GCS-enabled TensorFlow build."
        )


def split_spec(split, config):
    if split == config.train_split:
        path, total, count, seed, expected = (
            config.training_path,
            1000,
            config.num_train_scenarios,
            config.train_seed,
            config.train_per_shard,
        )
    elif split == config.val_split:
        path, total, count, seed, expected = (
            config.validation_path,
            150,
            config.num_val_scenarios,
            config.val_seed,
            config.val_per_shard,
        )
    else:
        raise ValueError("Unknown split")
    root = (config.data_path or config.root).rstrip("/")
    path = path or f"{root}/uncompressed/tf_example/{split}/{split}_tfexample.tfrecord@{total}"
    return path, count, seed, expected


def shard_order(total, count, seed, expected, margin):
    if min(total, count, expected) < 1 or margin < 0:
        raise ValueError("Invalid shard settings")
    order = np.random.default_rng(seed).permutation(total).tolist()
    n = math.ceil(count / expected) + margin
    return sorted(order[:n]) + order[n:]


def scenario_id(record):
    return tf.io.parse_single_example(
        record, {"scenario/id": tf.io.FixedLenFeature([], tf.string)}
    )["scenario/id"]


def digest(ids):
    """SHA256 of UTF-8 IDs sorted and joined by LF without trailing LF."""
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def validate(m, split, config):
    if not isinstance(m, dict):
        raise ValueError("Expected manifest object")
    path, count, seed, expected = split_spec(split, config)
    ids = m.get("scenario_ids")
    if (
        not isinstance(ids, list)
        or m.get("count") != count
        or len(ids) != count
        or not all(isinstance(i, str) and i and "\n" not in i for i in ids)
    ):
        raise ValueError("Invalid scenario IDs or count")
    if len(set(ids)) != count:
        raise ValueError("Duplicate scenario IDs")
    if m.get("sha256") != digest(ids):
        raise ValueError("Manifest sha256 mismatch")
    order = shard_order(
        len(generate_sharded_filenames(path)), count, seed, expected, config.shard_margin
    )
    shards = m.get("shards")
    if (
        not isinstance(shards, list)
        or not shards
        or any(type(i) is not int for i in shards)
        or shards != order[: len(shards)]
        or any(
            m.get(k) != v
            for k, v in dict(dataset=DATASET, split=split, seed=seed, rule=RULE).items()
        )
    ):
        raise ValueError("Manifest metadata or shard mismatch")
    return m


def load_manifest(path, split, config=DEFAULT_DATA):
    path = Path(path)
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(f"Missing manifest {path}. Run the manifests stage on the pod.")
    return validate(json.loads(path.read_text()), split, config)


def generate_manifest(path, split, config=DEFAULT_DATA):
    pattern, count, seed, expected = split_spec(split, config)
    files = generate_sharded_filenames(pattern)
    shards, ids = [], []
    for index in shard_order(len(files), count, seed, expected, config.shard_margin):
        shards.append(index)
        records = tf.data.TFRecordDataset(files[index], buffer_size=16 << 20)
        ids.extend(
            i.decode() for i in records.map(scenario_id).take(count - len(ids)).as_numpy_iterator()
        )
        if len(ids) == count:
            break
    m = validate(
        dict(
            dataset=DATASET,
            split=split,
            rule=RULE,
            seed=seed,
            shards=shards,
            count=count,
            scenario_ids=ids,
            sha256=digest(ids),
        ),
        split,
        config,
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(m, indent=2) + "\n")
    tmp.replace(path)
    return m
