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
        horizon=40,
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
    x, y, ok, _ = extract(states, data.horizon)
    assert x.shape == (1, 40, WIDTH) and y.shape == (1, 40, 10, 2) and ok.all()
    cache = tmp_path / "cache"
    checkpoint = tmp_path / "checkpoints" / "cp1.msgpack"
    bc.build_cache(records, cache, cfg)
    bc.train(cache, checkpoint, cfg)
    history = json.loads(checkpoint.with_suffix(".losses.json").read_text())
    assert [r["lr"] for r in history["runs"]] == [1e-4, 3e-4]
    assert history["selected"]["val_ade"] == min(r["epochs"][0]["val_ade"] for r in history["runs"])
    out = tmp_path / "results.json"
    evaluate(
        scenes("validation", val, data),
        checkpoint,
        out,
        load_manifest(val, "validation", data)["sha256"],
        cfg,
    )
    result = json.loads(out.read_text())
    assert result["planners"]["bc"]["open_loop"]["ade_m"]["n"] == 40
    assert result["planners"]["log_replay"]["drift"]["4s"]["position_m"]["mean"] == 0
    for planner in ("log_replay", "idm", "bc"):
        assert result["scenarios"][planner][0]["scenario_id"] == "intersection"
        assert len(result["scenarios"][planner][0]["drift"]) == 3
        for metric in ("collision", "offroad", "progress"):
            summary = result["planners"][planner][metric]
            assert summary["n"] == 1 and len(summary["ci95"]) == 2


def turning_scene(curvature=0.025, gap=30, stop=False):
    """Independent 10 Hz bicycle log and a slow or temporarily stopped leader."""
    import jax.numpy as jnp
    from waymax import datatypes

    state = make_scene("straight")
    tr = state.log_trajectory
    yaw = jnp.arange(91) * curvature
    direction = jnp.stack([jnp.cos(yaw), jnp.sin(yaw)], axis=1)
    xy = jnp.cumsum(direction, axis=0) - direction
    index = 10 + gap
    velocity = 0.0 if stop else 2.0

    def tracks(field, values, lead):
        return field.at[0].set(values).at[1].set(lead)

    log = tr.replace(
        x=tracks(tr.x, xy[:, 0], xy[index, 0]),
        y=tracks(tr.y, xy[:, 1], xy[index, 1]),
        yaw=tracks(tr.yaw, yaw, yaw[index]),
        vel_x=tracks(tr.vel_x, 10 * direction[:, 0], velocity * direction[index, 0]),
        vel_y=tracks(tr.vel_y, 10 * direction[:, 1], velocity * direction[index, 1]),
        valid=tr.valid.at[2].set(False).at[1, 50:].set(not stop),
    )
    return datatypes.update_state_by_log(
        state.replace(
            timestep=jnp.array(-1),
            sdc_paths=None,
            log_trajectory=log,
            sim_trajectory=datatypes.fill_invalid_trajectory(log),
        ),
        11,
    )


def test_leader_and_turn():
    from crashhunter.env.rollout import rollout

    for curvature in (0.0, 0.025):
        state = turning_scene(curvature)
        assert rollout(state, 1).sim_trajectory.speed[0, 11] < 10
    state = turning_scene(gap=9, stop=True)
    tr = rollout(state, 80).sim_trajectory
    assert tr.speed[0, 49] < 0.1 and tr.speed[0, 85] > 4
    # Nearest point on each logged segment.
    xy = np.asarray(state.log_trajectory.xy[0])
    delta = np.diff(xy, axis=0)
    diff = np.asarray(tr.xy[0])[:, None] - xy[:-1]
    u = np.clip((diff * delta).sum(-1) / (delta**2).sum(-1), 0, 1)
    error = np.linalg.norm(diff - u[..., None] * delta, axis=-1).min(axis=1)
    assert error.max() < 0.5


def oracle(s):
    import jax.numpy as jnp

    from crashhunter.features import frame, future
    from crashhunter.planners.tracking import action

    points, valid = future(s)
    # Extend only missing tail points along the final logged tangent.
    ego, origin, rotation = frame(s)
    log = s.log_trajectory
    extra = (s.timestep + 2 * jnp.arange(1, 11) - 90) * 0.1
    tail = log.xy[ego, -1] - origin + extra[:, None] * log.vel_xy[ego, -1]
    return action(s, jnp.where(valid[:, None], points, tail @ rotation))


def test_teacher_tfrecord(tmp_path):
    from crashhunter.env.rollout import rollout

    prefix = tmp_path / "turn"
    with tf.io.TFRecordWriter(f"{prefix}-00000-of-00001") as writer:
        writer.write(serialize(turning_scene(), "turn"))
    data = DataConfig(training_path=f"{prefix}@1", num_train_scenarios=1, max_num_objects=3)
    manifest = tmp_path / "subset.json"
    generate_manifest(manifest, "training", data)
    _, state = next(scenes("training", manifest, data))
    tr = rollout(state, 80, oracle).sim_trajectory
    log = state.log_trajectory
    offset = np.asarray(tr.xy[0] - log.xy[0])
    yaw = np.asarray(log.yaw[0])
    error = np.linalg.norm(offset, axis=-1)
    lateral = abs(offset[:, 1] * np.cos(yaw) - offset[:, 0] * np.sin(yaw))
    print("oracle max position, lateral, final", error.max(), lateral.max(), error[-1])
    assert error.max() < 0.3


def test_straight_and_stop():
    import jax.numpy as jnp

    from crashhunter.env.rollout import rollout

    state = make_scene("straight")
    tr = rollout(state, 80, oracle).sim_trajectory
    np.testing.assert_allclose(tr.xy[0], state.log_trajectory.xy[0], atol=0.001)
    log = state.log_trajectory
    t = jnp.clip((jnp.arange(91) - 10) * 0.1, 0, 4)
    log = log.replace(
        x=log.x.at[0, 10:].set((10 + 10 * t - 1.25 * t * t)[10:]),
        vel_x=log.vel_x.at[0].set(10 - 2.5 * t),
    )
    tr = rollout(state.replace(log_trajectory=log), 80, oracle).sim_trajectory
    assert tr.speed[0, -1] < 0.05 and abs(tr.x[0, -1] - 30) < 0.3


def test_old_idm_conversion_loses_turn():
    import jax.numpy as jnp
    from waymax import agents

    from crashhunter.features import MODEL

    state = turning_scene()
    tr = state.current_sim_trajectory
    target = agents.IDMRoutePolicy(desired_vel=10.0).update_trajectory(state)
    assert target.yaw[0, 0] > tr.yaw[0, 0] + 0.02
    next_frame = tr.replace(
        yaw=target.yaw, vel_x=target.vel_x, vel_y=target.vel_y, x=target.x, y=target.y
    )
    pair = jax.tree.map(lambda x, y: jnp.concatenate([x, y], axis=-1), tr, next_frame)
    action = MODEL.inverse(pair, state.object_metadata, 0)
    assert abs(action.data[0, 1]) < 1e-5


def test_fast_ego_with_logged_follower():
    import jax.numpy as jnp
    from waymax import datatypes

    from crashhunter.env.rollout import rollout
    from crashhunter.eval.metrics import baseline_metrics
    from crashhunter.planners.idm import make_idm_planner

    scene = make_scene("straight")
    tr = scene.log_trajectory
    x = 2 * tr.x[0]
    log = tr.replace(
        x=tr.x.at[0].set(x).at[1].set(x - 12),
        vel_x=tr.vel_x.at[:2].set(20),
        valid=tr.valid.at[2].set(False),
    )
    state = datatypes.update_state_by_log(
        scene.replace(log_trajectory=log, timestep=jnp.array(-1)), 11
    )
    slow = rollout(state, 30, make_idm_planner(desired_vel=10))
    assert baseline_metrics(slow, 11)["collision"]
    assert not baseline_metrics(rollout(state, 30), 11)["collision"]
