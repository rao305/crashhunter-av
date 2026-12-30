"""Unbatched Waymax transitions. Vectorize with jax.vmap."""

from dataclasses import asdict
from typing import NamedTuple

import jax
import jax.numpy as jnp
from waymax import datatypes as dt
from waymax.dynamics.abstract_dynamics import apply_trajectory_update_to_state

from crashhunter.adversary import rewards
from crashhunter.adversary.selection import local, select_adversary
from crashhunter.config import CP2AdversaryConfig
from crashhunter.features import MODEL
from crashhunter.planners.idm import make_idm_planner

DEFAULT_CONFIG = CP2AdversaryConfig()


class EnvState(NamedTuple):
    scene: dt.SimulatorState
    index: jax.Array
    start: jax.Array
    end: jax.Array


# Relative position (m), sin/cos heading, relative velocity (m/s),
# own speed (m/s), path offset (m), ego speed (m/s), remaining fraction.
OBS_SCALE = (10, 4, 0.2, 1, 5, 2, 15, 4, 15, 1)


def observe(s):
    f = s.scene.current_sim_trajectory
    i = s.index
    e = jnp.argmax(s.scene.object_metadata.is_sdc)
    yaw = f.yaw[i, 0]
    angle = f.yaw[e, 0] - yaw
    pos = local(f.xy[e, 0] - f.xy[i, 0], yaw)
    vel = local(f.vel_xy[e, 0] - f.vel_xy[i, 0], yaw)
    remaining = (s.end - s.scene.timestep) / jnp.maximum(s.end - s.start, 1)
    return jnp.array(
        [
            *pos,
            jnp.sin(angle),
            jnp.cos(angle),
            *vel,
            f.speed[i, 0],
            rewards.path_error(s.scene, i)[1],
            f.speed[e, 0],
            remaining,
        ],
        dtype=jnp.float32,
    )


def reset(scene, config=DEFAULT_CONFIG):
    """Requires a valid ego and at least one eligible non-ego vehicle."""
    i = select_adversary(scene, config.selection_radius_m)
    m = scene.object_metadata
    mask = m.is_sdc | (jnp.arange(scene.num_objects) == i)
    scene = scene.replace(object_metadata=m.replace(is_modeled=mask, is_controlled=mask))
    n = scene.remaining_timesteps
    if config.horizon is not None:
        n = jnp.minimum(n, config.horizon)
    s = EnvState(scene, i, scene.timestep, scene.timestep + n)
    return s, observe(s)


MAX_ACCEL = 3.0
MAX_BRAKING = 6.0
MAX_LATERAL = 5.0


def clip_action(action, speed):
    """Acceleration [-6,3] m/s² without reversing, |curvature| <= 0.3/m
    and lateral acceleration <= 5 m/s² at both ends of the 100 ms step.
    """
    a = jnp.clip(action[0], jnp.maximum(-MAX_BRAKING, -10 * speed), MAX_ACCEL)
    limit = jnp.minimum(0.3, MAX_LATERAL / jnp.maximum(1.0, speed + 0.1 * jnp.maximum(a, 0)) ** 2)
    return jnp.array([a, jnp.clip(action[1], -limit, limit)])


def step(s, action, config=DEFAULT_CONFIG, *, replay=False, planner=None):
    scene, i = s.scene, s.index
    if planner is None:
        planner = make_idm_planner(**asdict(config.idm))
    current = scene.current_sim_trajectory
    controlled = scene.object_metadata.is_sdc
    update = getattr(planner, "dynamics", MODEL).compute_update(planner(scene), current)
    if not replay:
        adversary = jnp.arange(scene.num_objects) == i
        u = clip_action(action, current.speed[i, 0])
        control = dt.Action(
            data=jnp.broadcast_to(u, (scene.num_objects, 2)), valid=adversary[:, None]
        )
        bicycle = MODEL.compute_update(control, current)
        update = jax.tree.map(lambda a, e: jnp.where(adversary[:, None], a, e), bicycle, update)
        controlled = controlled | adversary

    update.validate()
    trajectory = apply_trajectory_update_to_state(
        trajectory_update=update,
        sim_trajectory=scene.sim_trajectory,
        reference_trajectory=scene.log_trajectory,
        is_controlled=controlled,
        timestep=scene.timestep,
        allow_object_injection=True,
    )
    previous = scene
    scene = scene.replace(sim_trajectory=trajectory, timestep=scene.timestep + 1)
    s = s._replace(scene=scene)
    e = jnp.argmax(scene.object_metadata.is_sdc)
    info = dict(
        front_progress=rewards.front_proximity(scene, i) - rewards.front_proximity(previous, i),
        ego_collision=rewards.ego_collision(scene),
        ego_offroad=rewards.offroad(scene, e),
        adversary_at_fault=rewards.adversary_at_fault(scene, i),
        adversary_offroad=rewards.offroad(scene, i),
        kinematic_infeasible=rewards.kinematic_infeasible(scene, i),
        log_drift=rewards.log_drift(scene, i, config.drift_threshold_m),
    )
    done = (scene.timestep >= s.end) | info["ego_collision"] | info["ego_offroad"]
    return s, observe(s), rewards.combine_rewards(info, config), done, info
