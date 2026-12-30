"""Lossless Waymax shards with named leaves and no pickle dependency."""

from collections import Counter
from dataclasses import fields, is_dataclass
from pathlib import Path

import jax
import numpy as np
from waymax import datatypes as dt

from crashhunter.adversary.candidates import REASONS, inspect_candidate
from crashhunter.eval.metrics import write_metrics_json


def flatten(scene):
    for field in fields(scene):
        value = getattr(scene, field.name)
        if is_dataclass(value):
            for leaf in fields(value):
                yield f"{field.name}.{leaf.name}", getattr(value, leaf.name)
        elif value is not None:
            yield field.name, value


def restore(arrays):
    parts = dict(timestep=arrays["timestep"])
    for name, cls in dict(
        sim_trajectory=dt.Trajectory,
        log_trajectory=dt.Trajectory,
        object_metadata=dt.ObjectMetadata,
        roadgraph_points=dt.RoadgraphPoints,
        log_traffic_light=dt.TrafficLights,
        sdc_paths=dt.Paths,
    ).items():
        values = {k.split(".")[1]: v for k, v in arrays.items() if k.startswith(name + ".")}
        parts[name] = cls(**values) if values else None
    return dt.SimulatorState(**parts)


def build(iterator, directory, sha, shard_size=256, *, keep_all=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    counts = Counter(dict.fromkeys(REASONS, 0))
    entries, shards, batch = [], [], []

    def flush():
        name = f"{len(shards):04}.npz"
        np.savez_compressed(
            directory / name, **{k: np.stack([row[k] for row in batch]) for k in batch[0]}
        )
        shards.append(name)
        batch.clear()

    for number, (name, scene) in enumerate(iterator, 1):
        ok, code, i = jax.device_get(inspect_candidate(scene))
        counts[REASONS[int(code)]] += 1
        if ok or keep_all:
            entries.append(dict(scenario_id=name, adversary_index=int(i)))
            if keep_all:
                entries[-1]["candidate"] = bool(ok)
            batch.append(dict(flatten(jax.device_get(scene))))
            if len(batch) == shard_size:
                flush()
        if number % 100 == 0:
            print(
                f"cache split={directory.name} scenes={number} qualified={counts['qualified']}",
                flush=True,
            )
    if batch:
        flush()
    index = dict(
        manifest_sha256=sha,
        total=counts.total(),
        qualified=counts.pop("qualified"),
        reason_counts=counts,
        entries=entries,
        shards=shards,
    )
    write_metrics_json(directory / "index.json", index)
    return index


def load(directory, index):
    """Allocate host arrays once so random batches never decompress shards again."""
    n = len(index["entries"])
    if not n:
        raise ValueError("No qualifying scenes")
    arrays = {}
    start = 0
    for name in index["shards"]:
        with np.load(Path(directory) / name) as shard:
            end = start + len(shard["timestep"])
            for key in shard.files:
                x = shard[key]
                if not start:
                    arrays[key] = np.empty((n, *x.shape[1:]), x.dtype)
                arrays[key][start:end] = x
            start = end
    if start != n:
        raise ValueError("Incomplete scene cache")
    return restore(arrays)


def batch(pool, ids):
    return jax.tree.map(lambda x: x[ids], pool)


def selected(directory, index, ids):
    """Read selected rows without materializing the validation pool."""
    start = 0
    for name in index["shards"]:
        with np.load(Path(directory) / name) as shard:
            end = start + len(shard["timestep"])
            entries = index["entries"][start:end]
            rows = [i for i, entry in enumerate(entries) if entry["scenario_id"] in ids]
            if rows:
                pool = restore({key: shard[key][rows] for key in shard.files})
                for j, i in enumerate(rows):
                    yield entries[i]["scenario_id"], batch(pool, j)
            start = end
