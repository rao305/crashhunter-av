import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from waymax import datatypes

from crashhunter.config import CP1PlannerConfig, DataConfig
from crashhunter.env.rollout import rollout
from crashhunter.eval.baselines import evaluate
from crashhunter.eval.metrics import progression
from crashhunter.features import MODEL, WIDTH, examples, features, future, perturb
from crashhunter.fixtures.synthetic_scenes import make_scene
from crashhunter.planners import bc

CFG = CP1PlannerConfig(
    data=DataConfig(horizon=3, num_val_scenarios=1),
    hidden_sizes=(16,),
    scene_batch=1,
    batch_size=3,
    bc_epochs=2,
)


def test_features():
    state = make_scene("intersection")
    x = features(state)
    assert x.shape == (WIDTH,) and np.isfinite(x).all()

    def transform(t):
        return t.replace(
            x=30 - t.y, y=t.x - 11, vel_x=-t.vel_y, vel_y=t.vel_x, yaw=t.yaw + jnp.pi / 2
        )

    r = state.roadgraph_points
    rotated = state.replace(
        sim_trajectory=transform(state.sim_trajectory),
        log_trajectory=transform(state.log_trajectory),
        roadgraph_points=r.replace(x=30 - r.y, y=r.x - 11, dir_x=-r.dir_y, dir_y=r.dir_x),
    )
    np.testing.assert_allclose(x, features(rotated), atol=1e-5)
    log = state.log_trajectory
    changed = log.replace(vel_x=log.vel_x.at[:, 11:].set(700))
    np.testing.assert_array_equal(x, features(state.replace(log_trajectory=changed)))


def test_projection_and_inverse():
    state = make_scene("straight").replace(sdc_paths=None)
    tr = state.sim_trajectory
    moved = tr.replace(x=tr.x.at[0, 10].set(22.5), y=tr.y.at[0, 10].set(3))
    assert float(progression(state.replace(sim_trajectory=moved))) == pytest.approx(0.25)

    def teacher(s):
        a = MODEL.inverse(s.log_trajectory, s.object_metadata, s.timestep)
        mask = s.object_metadata.is_sdc[:, None]

        return datatypes.Action(data=jnp.where(mask, a.data, 0), valid=mask & a.valid)

    # Construct a dynamically feasible log with nonzero acceleration and curvature.
    def turn(s):
        mask = s.object_metadata.is_sdc[:, None]
        return datatypes.Action(data=jnp.where(mask, jnp.array([1.5, 0.04]), 0), valid=mask)

    reference = rollout(state, 5, turn)
    state = state.replace(log_trajectory=reference.sim_trajectory)
    final = rollout(state, 5, teacher)
    np.testing.assert_allclose(
        final.sim_trajectory.vel_xy[0, :16], state.log_trajectory.vel_xy[0, :16], atol=2e-5
    )
    np.testing.assert_allclose(
        final.sim_trajectory.xy[0, :16], state.log_trajectory.xy[0, :16], atol=1e-5
    )


def test_bc(tmp_path):
    scene = make_scene("straight").replace(sdc_paths=None)
    scenes = [("example", scene)]
    bc.build_cache(scenes + [("other", make_scene("merge"))], tmp_path, CFG)
    batch = np.load(tmp_path / "0.npy").astype(np.float32)
    assert batch.shape == (3, WIDTH + 31)
    noisy = np.load(tmp_path / "0-dart.npy")
    assert noisy.dtype == np.float16 and not np.array_equal(noisy, batch)
    bc.build_cache(scenes, tmp_path / "repeat", CFG)
    np.testing.assert_array_equal(noisy, np.load(tmp_path / "repeat/0-dart.npy"))
    state = bc.initialize(CFG, 20)
    losses = []
    for _ in range(16):
        state, loss = bc.train_step(state, batch)
        losses.append(float(loss))
    assert losses[-1] < losses[0]
    path = tmp_path / "bc.msgpack"
    bc.save(path, state.params, CFG)
    loaded = bc.load(path)
    jax.tree.map(np.testing.assert_array_equal, state.params, loaded["params"])
    assert loaded["spec"]["hidden_sizes"] == [16]
    np.testing.assert_allclose(
        bc.predictor(loaded)(features(scene)),
        state.apply_fn({"params": state.params}, features(scene)),
    )
    final = rollout(scene, 3, bc.planner(loaded))
    assert np.isfinite(final.sim_trajectory.xy).all()
    bc.train(tmp_path, path, CFG)
    out = tmp_path / "eval.json"
    evaluate(iter(scenes), path, out, "test", CFG)
    with pytest.raises(ValueError, match="Incomplete rollout"):
        evaluate([("short", scene.replace(timestep=jnp.array(89)))], path, out, "test", CFG)
    result = json.loads(out.read_text())
    assert result["meta"]["N"] == 1
    assert set(result["planners"]) == {"log_replay", "bc", "idm"}
    assert result["scenarios"]["bc"][0]["scenario_id"] == "example"
    for rows in result["scenarios"].values():
        row = rows[0]
        assert row["steps_executed"] == row["valid_ego_steps"] == 3
        assert row["final_timestep"] == 13
    assert result["meta"]["eval_wall_seconds"] > 0
    assert result["meta"]["steps_per_second"] == pytest.approx(
        9 / result["meta"]["eval_wall_seconds"]
    )


def test_frame_and_noise():
    state = make_scene("straight")
    tr = state.sim_trajectory
    x = features(state)
    np.testing.assert_allclose(x[81:87], [0, 0, 1, 0, 10 / 15, 0])
    assert np.max(abs(x)) < 2
    north = state.replace(sim_trajectory=tr.replace(yaw=tr.yaw.at[0, 10].set(jnp.pi / 2)))
    z = features(north)
    np.testing.assert_allclose(z[-34:-32], [0, -2 / 30], atol=1e-6)
    np.testing.assert_allclose(z[-2:], [0, -1], atol=1e-6)
    np.testing.assert_allclose(z[:4], [0, 9 / 30, 0, -1], atol=1e-6)
    shifted = perturb(state, jnp.array([0.5, 0.0, 0.1]))
    np.testing.assert_allclose(future(shifted)[0][:, 1], -0.5)
    np.testing.assert_allclose(features(shifted)[-2:], [1, -0.5 / 30])
    np.testing.assert_allclose(features(shifted)[:2], [-9.9 / 30, 0], atol=1e-6)
    clean, labels, mask, w = examples(state, 1)
    np.testing.assert_allclose(clean[0], x, atol=1e-6)
    assert mask.all() and w[0] == 1
    np.testing.assert_allclose(labels[0, :, 1], 0)
    log = state.log_trajectory
    log = log.replace(vel_x=log.vel_x.at[0, 10].set(0.5), valid=log.valid.at[0, 14].set(False))
    _, _, mask, w = examples(state.replace(log_trajectory=log), 1)
    assert w[0] == 0.25 and mask.sum() == 9 and not mask[0, 1]
