"""CPU fixture timing only. Uses randomly initialized BC and CP2 policies."""

import os

os.environ["JAX_PLATFORMS"] = "cpu"

import getpass
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import jax
import tensorflow as tf
from waymax.config import DatasetConfig

from crashhunter.config import CP1PlannerConfig, cp2_real_config
from crashhunter.data.womd import initial_state, preprocess
from crashhunter.eval.adversary import evaluate_batch
from crashhunter.fixtures.synthetic_scenes import SCENES, batch_scenes, make_scene
from crashhunter.planners import bc, tracking
from crashhunter.train import ppo


def benchmark(label, scenes, c, params, planner):
    for size in (1, c.num_envs):
        batch = jax.block_until_ready(batch_scenes(*(scenes[i % len(scenes)] for i in range(size))))
        for replay in (False, True):
            start = time.perf_counter()
            run = evaluate_batch.lower(params, batch, c, planner, replay).compile()
            compile_s = time.perf_counter() - start
            jax.block_until_ready(run(params, batch))
            start = time.perf_counter()
            for _ in range(3):
                jax.block_until_ready(run(params, batch))
            elapsed = time.perf_counter() - start
            mode = "replay" if replay else "trained"
            print(
                f"fixture timing only {label} batch={size} {mode} compile_s={compile_s:.3f} steady_s_per_scene={elapsed / (3 * size):.6f}",
                flush=True,
            )


def main():
    c = cp2_real_config()
    cfg = CP1PlannerConfig()
    planner = bc.planner(
        dict(
            params=bc.initialize(cfg, 1).params,
            spec=dict(hidden_sizes=cfg.hidden_sizes, tracker=asdict(tracking.Tracker())),
        )
    )
    params = ppo.initialize(0)
    benchmark("synthetic", [make_scene(k) for k in SCENES], c, params, planner)
    root = Path(tempfile.gettempdir()) / f"pytest-of-{getpass.getuser()}"
    files = sorted(
        root.glob("pytest-*/test_local_pipeline*/uncompressed/tf_example/training/*.tfrecord*"),
        key=lambda p: p.stat().st_mtime,
    )
    if files:
        path = str(files[-1])
        raw = next(iter(tf.data.TFRecordDataset(path)))
        fields = preprocess(raw, DatasetConfig(path=path), c.data.max_num_objects)
        scene = initial_state({k: v.numpy() for k, v in fields.items()})
        benchmark("WOMD", [scene], c, params, planner)
    else:
        print("No local WOMD test fixture found")


if __name__ == "__main__":
    main()
