"""Ego-only IDM on spatially sampled logged waypoints."""

import jax.numpy as jnp
from waymax import datatypes, dynamics
from waymax.utils import geometry

from crashhunter.config import IDMConfig
from crashhunter.features import project


def make_idm_planner(**options):
    """Use Waymax's IDM law on the first occupied metre of the ego corridor.

    Waymax takes a fixed time slice, which can shift backwards near the
    end of a log. Sample forward by arc length instead, extending only
    the detection corridor beyond the last valid segment.
    """
    cfg = IDMConfig(**options)
    if cfg.desired_vel <= 0 or cfg.lookahead_m < 1 or cfg.headway_m < 0:
        raise ValueError("Invalid IDM speed or range")

    def action_fn(state):
        tr = state.current_sim_trajectory
        mask = state.object_metadata.is_sdc
        ego = jnp.argmax(mask)
        log = state.log_trajectory
        xy = log.xy[ego]
        origin = tr.xy[ego, 0]
        arc, ends, lengths, delta = project(xy, log.valid[ego], origin)
        remaining = jnp.maximum(0.0, ends[-1] - arc)
        speed = tr.speed[ego, 0]

        def pose(distance):
            query = jnp.minimum(arc + distance, ends[-1])
            idx = jnp.searchsorted(ends, query).clip(0, len(ends) - 1)
            idx = jnp.where(query <= 0, jnp.argmax(lengths > 0), idx)
            frac = 1 - (ends[idx] - query) / jnp.maximum(lengths[idx], 1e-8)
            point = xy[idx] + frac[..., None] * delta[idx]
            angle = log.yaw[ego, idx]
            yaw = angle + frac * geometry.wrap_yaws(log.yaw[ego, idx + 1] - angle)
            yaw = jnp.where(ends[-1] > 0, yaw, tr.yaw[ego, 0])
            direction = jnp.stack((jnp.cos(yaw), jnp.sin(yaw)), axis=-1)
            point = jnp.where(ends[-1] > 0, point, origin)
            return (
                point + jnp.maximum(0.0, distance - remaining)[..., None] * direction,
                yaw,
                direction,
            )

        distances = jnp.arange(1, cfg.lookahead_m + cfg.headway_m + 1)
        points, angles, _ = pose(distances)
        boxes = tr.stack_fields(["x", "y", "length", "width", "yaw"])[:, 0]
        probes = jnp.column_stack((points, jnp.broadcast_to(boxes[ego, 2:4], points.shape), angles))
        occupied = geometry.has_overlap(*jnp.broadcast_arrays(probes[:, None], boxes[None]))
        hits = occupied & (tr.valid[:, 0] & ~mask)
        first = jnp.argmax(hits.any(axis=1))
        leader = jnp.min(jnp.where(hits[first], tr.speed[:, 0], jnp.inf))
        gap = cfg.min_spacing + jnp.maximum(
            0.0,
            speed * cfg.time_headway
            + speed * (speed - leader) / (2 * jnp.sqrt(cfg.max_accel * cfg.comfortable_decel)),
        )
        interaction = jnp.where(hits.any(), (gap / distances[first]) ** 2, 0.0)
        accel = cfg.max_accel * (1 - (speed / cfg.desired_vel) ** 4 - interaction)
        new_speed = jnp.maximum(0.0, speed + 0.1 * accel)
        travel = jnp.minimum(remaining, 0.05 * (speed + new_speed))
        point, yaw, direction = pose(travel)
        velocity = direction * jnp.where(travel >= remaining, 0.0, new_speed)
        command = jnp.concatenate((point, yaw[None], velocity))
        return datatypes.Action(
            data=jnp.where(mask[:, None], command, 0.0), valid=mask[:, None] & tr.valid
        )

    action_fn.dynamics = dynamics.StateDynamics()
    return action_fn


ego_action = make_idm_planner()
