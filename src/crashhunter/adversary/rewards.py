"""Boolean events and excess drift are weighted once per simulation step."""

import jax
import jax.numpy as jnp
from waymax.metrics.roadgraph import is_offroad
from waymax.utils import geometry

from crashhunter.adversary import motion
from crashhunter.adversary.selection import local
from crashhunter.config import CP2AdversaryConfig

DEFAULT_CONFIG = CP2AdversaryConfig()


def ego_collision(state):
    f = state.current_sim_trajectory
    mask = state.object_metadata.is_sdc
    e = jnp.argmax(mask)
    boxes = f.stack_fields(["x", "y", "length", "width", "yaw"])[:, 0]
    hits = geometry.has_overlap(boxes, jnp.broadcast_to(boxes[e], boxes.shape))
    return (hits & ~mask & f.valid[:, 0] & f.valid[e, 0]).any()


def offroad(state, index):
    frame = jax.tree.map(lambda x: x[index][None], state.current_sim_trajectory)
    return is_offroad(frame, state.roadgraph_points)[0]


def kinematic_infeasible(state, index, config=DEFAULT_CONFIG, action=None, start=0):
    tr = state.sim_trajectory
    ids = state.timestep + jnp.arange(-config.persistence_steps - 1, 1)
    k = jnp.maximum(ids, start)
    return motion.infeasible(
        tr.speed[index, k], tr.yaw[index, k], tr.valid[index, k] & (ids >= start), config, action
    )


def path_error(state, index):
    """Distance, signed lateral error and heading error at closest valid segment."""
    f = state.current_sim_trajectory
    log = state.log_trajectory
    p = log.xy[index]
    valid = log.valid[index]
    # Include endpoints and isolated valid samples without crossing gaps.
    d = jnp.diff(p, axis=0, append=p[-1:])
    d = jnp.where((valid & jnp.roll(valid, -1))[:, None], d, 0.0)
    r = f.xy[index, 0] - p
    t = jnp.clip((r * d).sum(-1) / jnp.maximum((d * d).sum(-1), 1e-8), 0, 1)
    error = r - t[:, None] * d
    dist = jnp.where(valid, jnp.linalg.norm(error, axis=-1), jnp.inf)
    i = jnp.argmin(dist)
    yaw = log.yaw[index, i]
    return (
        jnp.where(valid.any(), dist[i], 0.0),
        local(error[i], yaw)[1],
        geometry.wrap_yaws(f.yaw[index, 0] - yaw),
    )


def log_drift(state, index, threshold=CP2AdversaryConfig.drift_threshold_m):
    return jnp.maximum(path_deviation(state, index) - threshold, 0.0)


def path_deviation(state, index):
    return jnp.where(state.current_sim_trajectory.valid[index, 0], path_error(state, index)[0], 0.0)


def adversary_at_fault(state, index, start=0):
    """Require actual pair overlap, then apply the shared motion rule."""
    tr = state.sim_trajectory
    f = state.current_sim_trajectory
    e = jnp.argmax(state.object_metadata.is_sdc)
    boxes = f.stack_fields(["x", "y", "length", "width", "yaw"])[:, 0]
    hit = geometry.has_overlap(boxes[e], boxes[index]) & f.valid[e, 0] & f.valid[index, 0]
    return hit & motion.track_fault(
        tr.xy[index] - tr.xy[e],
        tr.yaw[e],
        tr.vel_xy[e],
        tr.vel_xy[index],
        tr.valid[e] & tr.valid[index],
        state.timestep,
        start,
    )


def front_proximity(state, index):
    """Smooth proximity to bumper contact ahead of ego in its frame.

    Frame differences telescope to at most one unit of undiscounted
    progress per episode. Moving away reverses the shaping reward.
    """
    f = state.current_sim_trajectory
    e = jnp.argmax(state.object_metadata.is_sdc)
    x, y = local(f.xy[index, 0] - f.xy[e, 0], f.yaw[e, 0])
    gap = x - (f.length[index, 0] + f.length[e, 0]) / 2
    return jnp.exp(-0.5 * ((gap / 8) ** 2 + (y / 4) ** 2))


def combine_rewards(info, config=DEFAULT_CONFIG):
    c = config
    fault = info["adversary_at_fault"]
    return (
        c.ego_collision_reward * (info["ego_collision"] & jnp.logical_not(fault))
        + c.front_progress_reward * info["front_progress"]
        + c.ego_offroad_reward * info["ego_offroad"]
        - c.adversary_at_fault_penalty * fault
        - c.kinematic_infeasibility_penalty * info["kinematic_infeasible"]
        - c.adversary_offroad_penalty * info["adversary_offroad"]
        - c.log_drift_penalty * info["log_drift"]
    )
