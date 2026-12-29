"""Local TFExample round trip with complete synthetic logs."""

import json

import jax
import numpy as np
import tensorflow as tf
from waymax.dataloader import womd_utils

from crashhunter.config import CP1PlannerConfig, DataConfig
from crashhunter.data.manifests import generate_manifest, load_manifest
from crashhunter.data.womd import batches, scenes
from crashhunter.eval.baselines import evaluate
from crashhunter.features import WIDTH, extract
from crashhunter.fixtures.synthetic_scenes import make_scene
from crashhunter.planners import bc


def serialize(state, name):
    # Waymax's observation serializer masks the future. Convert all three
    # intervals from the complete log instead.
    values = womd_utils._object_metadata_to_dict(state.object_metadata)
    values.update(womd_utils._roadgraph_to_dict(state.roadgraph_points))
    for period, span in (
        ("past", slice(10)),
        ("current", slice(10, 11)),
        ("future", slice(11, None)),
    ):
        tr, lights = jax.tree.map(
            lambda x, span=span: x[:, span], (state.log_trajectory, state.log_traffic_light)
        )
        values.update(womd_utils._trajectory_to_dict(tr, period))
        values.update(womd_utils._traffic_light_to_dict(lights, period, tr.timestamp_micros[0]))
    example = tf.train.Example()
    fields = example.features.feature
    fields["scenario/id"].bytes_list.value.append(name.encode())
    for key, spec in womd_utils.get_features_description().items():
        src = np.asarray(values[key])
        if src.ndim < len(spec.shape):
            src = src[:, None]
        padded = np.full(spec.shape, 0 if key.endswith("/valid") else -1, spec.dtype.as_numpy_dtype)
        padded[tuple(slice(n) for n in src.shape)] = src
        field = fields[key].float_list if spec.dtype == tf.float32 else fields[key].int64_list
        field.value.extend(padded.ravel())
    return example.SerializeToString()


def test_local_pipeline(tmp_path):
    def write(split, names):
        folder = tmp_path / "uncompressed" / "tf_example" / split
        folder.mkdir(parents=True)
        prefix = folder / f"{split}_tfexample.tfrecord"
        for i, name in enumerate(names):
            with tf.io.TFRecordWriter(f"{prefix}-{i:05d}-of-{len(names):05d}") as writer:
                writer.write(serialize(make_scene(name), name))
        return f"{prefix}@{len(names)}"

    data = DataConfig(
        root=str(tmp_path),
        training_path=write("training", ["straight", "merge"]),
        validation_path=write("validation", ["intersection"]),
        num_train_scenarios=2,
        num_val_scenarios=1,
        horizon=3,
    )
    cfg = CP1PlannerConfig(data=data, scene_batch=1, bc_epochs=1, hidden_sizes=(8,), batch_size=3)
    train = tmp_path / "training.json"
    val = tmp_path / "validation.json"
    for split, path in (("training", train), ("validation", val)):
        assert generate_manifest(path, split, data) == load_manifest(path, split, data)
    records = list(scenes("training", train, data))
    assert [key for key, _ in records] == ["straight", "merge"]
    for _, state in records:
        assert state.log_trajectory.x.shape == (128, 91)
        assert state.roadgraph_points.x.shape == (30000,)
        assert int(state.timestep) == 10 and state.object_metadata.is_sdc.sum() == 1
    _, states = next(batches(records, 1))
    x, y, ok = extract(states, data.horizon)
    assert x.shape == (1, 3, WIDTH) and y.shape == (1, 3, 2) and ok.all()
    cache = tmp_path / "cache"
    checkpoint = tmp_path / "checkpoints" / "cp1.msgpack"
    bc.build_cache(records, cache, cfg)
    bc.train(cache, checkpoint, cfg)
    history = json.loads(checkpoint.with_suffix(".losses.json").read_text())
    assert len(history) == 1 and np.isfinite([history[0]["train_mse"], history[0]["val_mse"]]).all()
    out = tmp_path / "results.json"
    evaluate(
        scenes("validation", val, data),
        checkpoint,
        out,
        load_manifest(val, "validation", data)["sha256"],
        cfg,
    )
    result = json.loads(out.read_text())
    for planner in ("log_replay", "idm", "bc"):
        assert result["scenarios"][planner][0]["scenario_id"] == "intersection"
        for metric in ("collision", "offroad", "progress"):
            summary = result["planners"][planner][metric]
            assert summary["n"] == 1 and len(summary["ci95"]) == 2
