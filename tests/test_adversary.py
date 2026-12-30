from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from waymax import datatypes as dt

from crashhunter.adversary import env, rewards
from crashhunter.adversary.selection import select_adversary
from crashhunter.config import fixture_sanity_config
from crashhunter.fixtures.synthetic_scenes import batch_scenes, make_scene
from crashhunter.train.ppo import controls, episode, model, train


@pytest.fixture(scope="module")
def scene():
    return make_scene("straight")


def place(scene, i, x, y, yaw=0.0):
    tr = scene.sim_trajectory
    return scene.replace(
        sim_trajectory=tr.replace(
            x=tr.x.at[i, 10].set(x), y=tr.y.at[i, 10].set(y), yaw=tr.yaw.at[i, 10].set(yaw)
        )
    )


@pytest.mark.parametrize(
    "one,two,want",
    [
        ((15, 0), (28, 4), 2),
        ((15, 0), (41, 4), 1),
        ((52, 4), (45, 0), 2),
        ((15, 3), (18, 4), 1),
        ((15, 0), (5, 0), 1),
    ],
)
def test_selection(scene, one, two, want):
    state = place(place(scene, 1, *one), 2, *two)
    assert jax.jit(select_adversary)(state) == want


def test_eligibility(scene):
    m = scene.object_metadata
    state = scene.replace(object_metadata=m.replace(object_types=m.object_types.at[2].set(2)))
    assert select_adversary(state) == 1
    tr = state.sim_trajectory
    assert (
        select_adversary(
            state.replace(sim_trajectory=tr.replace(valid=tr.valid.at[1, 10].set(False)))
        )
        == -1
    )


@pytest.mark.parametrize(
    "dx,y,ego_y,yaw,fault",
    [
        (-4, 0, 0, 0, True),
        (0, 1.5, 0, 0, False),
        (4, 0, 0, 0, False),
        (1, 1.5, 0.7, 0, False),
        (1, 1, 0, 0.3, False),
    ],
)
def test_contact(scene, dx, y, ego_y, yaw, fault):
    state = place(place(scene, 0, 10, ego_y, yaw), 2, 10 + dx, y)
    assert rewards.ego_collision(state)
    assert bool(rewards.adversary_at_fault(state, 2)) == fault


def test_third_party(scene):
    state = place(scene, 1, 11, 0)
    assert rewards.ego_collision(state)
    assert not rewards.adversary_at_fault(state, 2)


def test_realism(scene):
    for i in (0, 2):
        assert not rewards.offroad(scene, i)
        assert rewards.offroad(place(scene, i, 10, 7), i)
    assert not rewards.kinematic_infeasible(scene, 2)
    tr = scene.sim_trajectory
    assert rewards.kinematic_infeasible(
        scene.replace(sim_trajectory=tr.replace(vel_x=tr.vel_x.at[2, 10].set(30))), 2
    )
    assert rewards.log_drift(place(scene, 2, 12.4, 0), 2) == 0
    assert rewards.log_drift(place(scene, 2, 12.4, -2), 2) == pytest.approx(2)


def test_weights():
    info = dict(
        ego_collision=False,
        ego_offroad=False,
        adversary_at_fault=False,
        adversary_offroad=False,
        kinematic_infeasible=False,
        log_drift=0.0,
        front_progress=0.0,
    )
    for key in info:
        val = rewards.combine_rewards({**info, key: True})
        assert val > 0 if key.startswith("ego") or key == "front_progress" else val < 0
    assert rewards.combine_rewards(dict(info, ego_collision=True, adversary_at_fault=True)) == -5


def test_clip():
    np.testing.assert_allclose(env.clip_action([20.0, 1.0], 10.0), [3.0, 5 / 10.3**2], rtol=1e-6)
    np.testing.assert_allclose(env.clip_action([-10.0, -2.0], 10.0), [-6.0, -0.05])


def test_batch(scene):
    tr = scene.sim_trajectory
    slow = scene.replace(sim_trajectory=tr.replace(vel_x=tr.vel_x.at[0, 10].set(5)))
    c = replace(fixture_sanity_config(), horizon=1)
    states, obs = jax.jit(jax.vmap(lambda s: env.reset(s, c)))(batch_scenes(scene, slow))
    assert obs.shape == (2, 10) and obs.dtype == jnp.float32
    np.testing.assert_allclose(obs[0, :2], [7, -4])
    ns, no, r, d, info = jax.jit(jax.vmap(env.step))(states, jnp.full((2, 2), 99.0))
    assert no.shape == obs.shape and r.shape == d.shape == (2,) and d.all()
    assert (no[:, -1] == 0).all() and not info["ego_collision"].any()
    f = ns.scene.current_sim_trajectory
    assert 5 < f.speed[1, 0, 0] < 6
    assert f.speed[0, 2, 0] == pytest.approx(11.3) and f.yaw[0, 2, 0] > 0
    np.testing.assert_allclose(f.xy[:, 1, 0], ns.scene.log_trajectory.xy[:, 1, 11])


def test_replay(scene):
    def advance(s, _):
        ns, _, _, _, info = env.step(s, None, replay=True)
        return ns, info["ego_collision"]

    s, _ = env.reset(scene)
    final, hits = jax.lax.scan(advance, s, None, length=80)
    assert not hits.any()
    np.testing.assert_allclose(final.scene.sim_trajectory.xy[1:], scene.log_trajectory.xy[1:])


def test_smoke():
    c = replace(fixture_sanity_config(), num_envs=2, rollout_length=4, total_steps=16)
    params, h = train(c, "straight", 0)
    assert h["loss"].shape == (2,)
    assert all(np.isfinite(x).all() for x in jax.tree.leaves((params, h)))


def test_early_termination(scene):
    hit = place(scene, 2, 6, 0)
    outside = place(scene, 0, 10, -3)
    states, _ = jax.vmap(env.reset)(batch_scenes(hit, outside))

    # IDM projects back onto the log. Coast straight to keep the displaced ego off-road.
    def coast(scene):
        return dt.Action(
            data=jnp.zeros((scene.num_objects, 2)), valid=scene.object_metadata.is_sdc[:, None]
        )

    advance = jax.vmap(lambda s: env.step(s, jnp.zeros(2), planner=coast))
    ns, _, reward, done, info = jax.jit(advance)(states)
    assert done.all() and (ns.scene.timestep < ns.end).all()
    assert info["ego_collision"][0] and info["adversary_at_fault"][0] and reward[0] < 0
    assert info["ego_offroad"][1] and reward[1] > 0


def test_progress(scene):
    contact = place(scene, 2, 14.5, 0)
    assert rewards.front_proximity(contact, 2) == pytest.approx(1.0)
    assert rewards.front_proximity(place(scene, 2, 14.5, 4), 2) < 1
    assert rewards.front_proximity(place(scene, 2, 20, 0), 2) < 1
    c = fixture_sanity_config()
    s, _ = env.reset(scene, c)
    ns, _, r, _, info = env.step(s, jnp.zeros(2), c)
    delta = rewards.front_proximity(ns.scene, 2) - rewards.front_proximity(scene, 2)
    assert delta > 0
    assert r - rewards.combine_rewards(info, replace(c, front_progress_reward=0)) == pytest.approx(
        c.front_progress_reward * delta
    )


def test_policy_controls(scene):
    np.testing.assert_allclose(controls(jnp.array([-2.0, 1.0]), 10.0), [-6, 0.05])
    np.testing.assert_allclose(controls(jnp.array([1.0, -0.5]), 5.0), [3, -0.1])
    c = replace(fixture_sanity_config(), decision_interval=3, horizon=7)
    key = jax.random.key(0)
    _, obs = env.reset(scene, c)
    params = model.init(key, obs)
    data, _ = episode(params, scene, key, c, 7, deterministic=True)
    np.testing.assert_array_equal(data["z"], np.zeros((3, 2)))
    np.testing.assert_array_equal(data["done"], [False, False, True])
