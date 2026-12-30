"""Boolean events and excess drift are weighted once per simulation step."""

import jax
import jax.numpy as jnp
from waymax.metrics.comfort import KinematicsInfeasibilityMetric
from waymax.metrics.roadgraph import is_offroad
from waymax.utils import geometry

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


def kinematic_infeasible(state, index):
    result = KinematicsInfeasibilityMetric().compute(state)
    return result.valid[index] & (result.value[index] > 0)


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
    return jnp.maximum(path_error(state, index)[0] - threshold, 0.0)


def adversary_at_fault(state, index):
    """Require pair overlap. Approximate contact x by the midpoint of the
    intersecting longitudinal projections in ego coordinates. A trailing
    center and rear-half contact imply fault. So does a sideswipe within
    75% of summed half-lengths when ego tracks its log within 0.5 m and 0.15 rad.
    """
    f = state.current_sim_trajectory
    e = jnp.argmax(state.object_metadata.is_sdc)
    boxes = f.stack_fields(["x", "y", "length", "width", "yaw"])[:, 0]
    hit = geometry.has_overlap(boxes[e], boxes[index]) & f.valid[e, 0] & f.valid[index, 0]
    x = local(f.xy[index, 0] - f.xy[e, 0], f.yaw[e, 0])[0]
    angle = f.yaw[index, 0] - f.yaw[e, 0]
    a, b = f.length[e, 0] / 2, f.length[index, 0] / 2
    extent = b * jnp.abs(jnp.cos(angle)) + f.width[index, 0] / 2 * jnp.abs(jnp.sin(angle))
    rear = (x < 0) & (jnp.maximum(-a, x - extent) + jnp.minimum(a, x + extent) < 0)
    _, y, yaw = path_error(state, e)
    side = (jnp.abs(x) < 0.75 * (a + b)) & (jnp.abs(y) < 0.5) & (jnp.abs(yaw) < 0.15)
    return hit & (rear | side)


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
