"""TEST ONLY. Synthetic CP2 artifacts and local TFRecords."""

import hashlib
import json
import runpy
import time
from dataclasses import replace

import imageio.v2 as imageio
import jax.numpy as jnp
import numpy as np
import pytest
import tensorflow as tf
from flax import serialization
from test_womd_pipeline import serialize
from waymax import datatypes

from crashhunter.adversary import cache
from crashhunter.config import CP1PlannerConfig, DataConfig, cp2_real_config
from crashhunter.data.manifests import generate_manifest
from crashhunter.eval.adversary import evaluate, mine
from crashhunter.fixtures.synthetic_scenes import make_scene
from crashhunter.pipelines import cp2
from crashhunter.planners import bc
from crashhunter.train.ppo import initialize

cli = runpy.run_path("scripts/render_cp2_clips.py")


def test_clip(tmp_path):
    scene = make_scene("straight")
    tr = scene.log_trajectory
    log = tr.replace(
        x=tr.x.at[2, 10].set(5), y=tr.y.at[2, 10].set(0), vel_x=tr.vel_x.at[2, 10].set(20)
    )
    scene = datatypes.update_state_by_log(
        scene.replace(log_trajectory=log, timestep=jnp.array(-1)), 11
    )
    directory = tmp_path / "validation"
    index = cache.build([("test", scene)], directory, "test")
    checkpoint = tmp_path / "mock.msgpack"
    cfg = CP1PlannerConfig(hidden_sizes=(8,))
    bc.save(checkpoint, bc.initialize(cfg, 1).params, cfg)
    planner, target = cp2.make_target("bc", {}, checkpoint)
    c = replace(cp2_real_config(), num_envs=1, horizon=3, decision_interval=1)
    params = initialize(0)
    path = tmp_path / cp2.PARAMS
    path.parent.mkdir()
    path.write_bytes(serialization.to_bytes(params))
    result, trace = tmp_path / cp2.RESULT, tmp_path / "trace.npz"
    evaluate(
        params,
        cache.load(directory, index),
        index["entries"],
        c,
        planner,
        dict(**target, configs=c.to_dict(), git_commit="test"),
        result,
        trace,
    )
    metrics = json.loads(result.read_text())
    mine(metrics, trace, tmp_path / cp2.BANK)
    out = tmp_path / "out"
    start = time.monotonic()
    cli["main"](
        [
            "--artifacts",
            str(tmp_path),
            "--source",
            "cache",
            "--cache-dir",
            str(directory),
            "--bc-checkpoint",
            str(checkpoint),
            "--out",
            str(out),
        ]
    )
    print("CPU main seconds", time.monotonic() - start)
    (clip,) = json.loads((out / "clips.json").read_text())["clips"]
    path = out / "test_seed0.mp4"
    assert clip["check"] == "ok" and clip["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    with imageio.get_reader(path) as reader:
        assert reader.count_frames() == clip["frames"] == 24
        assert reader.get_data(0).shape == (720, 1280, 3)
    with np.load(tmp_path / cp2.BANK) as data, np.load(trace) as traces:
        bank = {k: v[0] for k, v in data.items()}
        tracks = {k: v[0] for k, v in traces.items()}
    args = metrics["replay"]["scenarios"][0], metrics["trained"]["scenarios"][0], tracks
    assert cli["check"](bank, *args) == "ok"
    bank["first_collision_step"] += 1
    with pytest.raises(ValueError, match="first_collision_step"):
        cli["check"](bank, *args)
    with pytest.warns(RuntimeWarning, match="MISMATCH"):
        assert cli["check"](bank, *args, allow=True) == "mismatch"


def test_womd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for i in range(2):
        with tf.io.TFRecordWriter(f"val-{i:05d}-of-00002") as writer:
            writer.write(serialize(make_scene("straight"), str(i)))
    data = DataConfig(validation_path="val@2", num_val_scenarios=2)
    generate_manifest("manifests/validation.json", "validation", data)
    scenes = cli["load_scenes"]("womd", None, ["1"], data)
    assert list(scenes) == ["1"] and int(scenes["1"].timestep) == 10


def test_top_k():
    rows = [
        dict(
            scenario_id=name,
            category=cat,
            first_collision_step=t,
            realism_penalty=name == "p",
            at_fault=name == "f",
        )
        for name, cat, t in [
            ("p", "a", 1),
            ("f", "b", 2),
            ("x", "a", 5),
            ("z", "b", 9),
            ("b", "a", 4),
            ("a", "a", 4),
        ]
    ]
    assert cli["top_k"](rows, 5) == ["a", "z", "b", "x", "p"]
