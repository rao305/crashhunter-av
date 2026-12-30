"""Pure pursuit and longitudinal feedback for Waymax at 10 Hz."""

from dataclasses import dataclass

import jax.numpy as jnp
from waymax import datatypes

from crashhunter.features import MODEL, STRIDE


@dataclass(frozen=True)
class Tracker:
    lookahead_s: float = 0.8
    minimum_m: float = 3.0
    maximum_m: float = 15.0
    speed_gain: float = 2.0
    stop_speed: float = 0.2


def control(points, speed, cfg=Tracker()):
    path = jnp.vstack((jnp.zeros(2), points))
    arc = jnp.cumsum(jnp.linalg.norm(jnp.diff(path, axis=0), axis=1))
    distance = jnp.clip(speed * cfg.lookahead_s, cfg.minimum_m, cfg.maximum_m)
    i = jnp.minimum((arc < distance).sum(), len(points) - 1)
    start = jnp.where(i == 0, 0, arc[i - 1])
    fraction = jnp.clip((distance - start) / jnp.maximum(arc[i] - start, 1e-6), 0, 1)
    goal = path[i] + fraction * (path[i + 1] - path[i])
    curvature = 2 * goal[1] / jnp.maximum(goal @ goal, cfg.minimum_m**2)
    target = arc[10 // STRIDE - 1]
    accel = jnp.where(target < cfg.stop_speed, -10 * speed, cfg.speed_gain * (target - speed))
    spec = MODEL.action_spec()
    return jnp.clip(jnp.array([accel, curvature]), spec.minimum, spec.maximum)


def action(state, points, cfg=Tracker()):
    mask = state.object_metadata.is_sdc[:, None]
    speed = state.sim_trajectory.speed[jnp.argmax(mask), state.timestep]
    command = control(points, speed, cfg)
    return datatypes.Action(data=jnp.where(mask, command, 0), valid=mask)
