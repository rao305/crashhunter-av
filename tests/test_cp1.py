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
from crashhunter.features import SCALE, WIDTH, expert, features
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
        data, valid = expert(s, s.timestep)
        mask = s.object_metadata.is_sdc[:, None]

        return datatypes.Action(data=jnp.where(mask, data * SCALE, 0), valid=mask & valid)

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
    assert batch.shape == (3, WIDTH + 2)
    state = bc.initialize(CFG, 20)
    losses = []
    for _ in range(16):
        state, loss = bc.train_step(state, batch[:, :-2], batch[:, -2:])
        losses.append(float(loss))
    assert losses[-1] < losses[0]
    path = tmp_path / "bc.msgpack"
    bc.save(path, state.params)
    loaded = bc.load(path)
    jax.tree.map(np.testing.assert_array_equal, state.params, loaded["params"])
    np.testing.assert_array_equal(loaded["scale"], SCALE)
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


def test_low_speed_target():
    from crashhunter.features import MODEL

    state = make_scene("straight")
    tr = state.log_trajectory
    log = tr.replace(vel_x=tr.vel_x.at[0, 10:12].set(0.5), yaw=tr.yaw.at[0, 11].set(0.1))
    a, ok = expert(state.replace(log_trajectory=log), 10)
    assert not ok and a[1] == 0
    noisy = log.replace(vel_x=log.vel_x.at[0, 10:12].set(0.7), vel_y=log.vel_y.at[0, 11].set(0.1))
    a, ok = expert(state.replace(log_trajectory=noisy), 10)
    assert not ok and (a * SCALE)[1] == pytest.approx(MODEL.action_spec().maximum[1])
