"""Shared BC observations. Only route and goal may use the future log."""

import jax
import jax.numpy as jnp
from waymax import dynamics

MODEL = dynamics.InvertibleBicycleModel()

FEATURE_VERSION = 2
WAYPOINTS = 10
STRIDE = 2
WIDTH = 10 * 9 + 16 * 9 + 128 * 6 + 16 * 2 + 2


def project(xy, valid, position):
    """Project onto valid segments, returning arc coordinate and interpolation data."""
    d = jnp.diff(xy, axis=0)
    squared = (d * d).sum(-1)
    length = jnp.where(valid[:-1] & valid[1:], jnp.sqrt(squared), 0)
    fraction = jnp.clip(((position - xy[:-1]) * d).sum(-1) / jnp.maximum(squared, 1e-12), 0, 1)
    error = xy[:-1] + fraction[:, None] * d - position
    i = jnp.argmin(jnp.where(length > 0, (error**2).sum(-1), jnp.inf))
    ends = jnp.cumsum(length)
    return ends[i] - (1 - fraction[i]) * length[i], ends, length, d


def route(xy, valid, position):
    """Sample at fixed 2 m intervals from the projection, independent of log timing."""
    arc, ends, length, d = project(xy, valid, position)
    query = jnp.minimum(arc + 2 * jnp.arange(1, 17), ends[-1])
    i = jnp.searchsorted(ends, query).clip(0, len(ends) - 1)
    fraction = 1 - (ends[i] - query) / jnp.maximum(length[i], 1e-8)
    return jnp.where(ends[-1] > 0, xy[i] + fraction[:, None] * d[i], position)


def nearest(offset, valid, count):
    # Quantize squared distances to stabilize ordering of equidistant map samples.
    score = jnp.where(valid, -jnp.round((offset**2).sum(-1) * 100), -jnp.inf)
    _, idx = jax.lax.top_k(score, min(count, len(score)))
    return jnp.pad(idx, (0, max(0, count - len(score)))), jnp.arange(count) < len(score)


def frame(state):
    tr = state.sim_trajectory
    ego = jnp.argmax(state.object_metadata.is_sdc)
    t = state.timestep
    origin = tr.xy[ego, t]
    yaw = tr.yaw[ego, t]
    c, s = jnp.cos(yaw), jnp.sin(yaw)
    rotation = jnp.array([[c, -s], [s, c]])

    return ego, origin, rotation


def features(state):
    tr = state.sim_trajectory
    t = state.timestep
    ego, origin, rotation = frame(state)
    yaw = tr.yaw[ego, t]

    def agents(i, j, mask, velocity):
        angle = tr.yaw[i, j] - yaw
        ok = tr.valid[i, j] & mask
        data = jnp.column_stack(
            (
                (tr.xy[i, j] - origin) @ rotation / 30,
                jnp.cos(angle),
                jnp.sin(angle),
                (tr.vel_xy[i, j] - velocity) @ rotation / 15,
                tr.length[i, j] / 5,
                tr.width[i, j] / 5,
                ok,
            )
        )
        return jnp.where(ok[:, None], data, 0).ravel()

    times = t + jnp.arange(-9, 1)
    history = agents(ego, jnp.maximum(times, 0), times >= 0, 0)
    valid = tr.valid[:, t] & ~state.object_metadata.is_sdc
    idx, mask = nearest(tr.xy[:, t] - origin, valid, 16)
    objects = agents(idx, t, mask & valid[idx], tr.vel_xy[ego, t])
    road = state.roadgraph_points
    delta = road.xy - origin
    idx, mask = nearest(delta, road.valid, 128)
    ok = mask & road.valid[idx]
    direction = jnp.column_stack((road.dir_x[idx], road.dir_y[idx]))
    points = jnp.column_stack(
        (delta[idx] @ rotation / 30, direction @ rotation, road.types[idx] / 20, ok)
    )
    log = state.log_trajectory
    ahead = route(log.xy[ego], log.valid[ego], origin)
    times = jnp.arange(log.num_timesteps)
    goal = jnp.max(jnp.where(log.valid[ego] & (times <= t + 30), times, -1))
    target = jnp.where(goal >= t, log.xy[ego, goal] - origin, 0)
    return jnp.concatenate(
        (
            history,
            objects,
            jnp.where(ok[:, None], points, 0).ravel(),
            ((ahead - origin) @ rotation / 30).ravel(),
            target @ rotation / 30,
        )
    )


def future(state):
    ego, origin, rotation = frame(state)
    log = state.log_trajectory
    t = state.timestep
    times = t + STRIDE * jnp.arange(1, WAYPOINTS + 1)
    valid = (times < log.num_timesteps) & log.valid[ego, times] & log.valid[ego, t]
    xy = (log.xy[ego, times] - origin) @ rotation
    return jnp.where(valid[:, None], xy, 0), valid


def perturb(state, noise):
    """Transform ego history about its current centre, leaving the world and log fixed."""
    lateral, heading, speed_delta = noise
    ego, origin, axes = frame(state)
    tr = state.sim_trajectory
    c, s = jnp.cos(heading), jnp.sin(heading)
    transform = jnp.array([[c, s], [-s, c]]) * (1 + speed_delta)
    xy = (tr.xy[ego] - origin) @ transform + origin + lateral * axes[:, 1]
    vel = tr.vel_xy[ego] @ transform
    history = jnp.arange(tr.num_timesteps) <= state.timestep

    def update(field, values):
        return field.at[ego].set(jnp.where(history, values, field[ego]))

    return state.replace(
        sim_trajectory=tr.replace(
            x=update(tr.x, xy[:, 0]),
            y=update(tr.y, xy[:, 1]),
            vel_x=update(tr.vel_x, vel[:, 0]),
            vel_y=update(tr.vel_y, vel[:, 1]),
            yaw=update(tr.yaw, tr.yaw[ego] + heading),
        )
    )


def examples(state, horizon, noise=None):
    logged = state.replace(sim_trajectory=state.log_trajectory)
    ego = jnp.argmax(state.object_metadata.is_sdc)

    def sample(t, delta):
        scene = logged.replace(timestep=t)
        if delta is not None:
            scene = perturb(scene, delta)
        target, valid = future(scene)
        weight = jnp.where(state.log_trajectory.speed[ego, t] < 1, 0.25, 1.0)
        return features(scene), target, valid, weight

    return jax.vmap(sample)(state.timestep + jnp.arange(horizon), noise)


@jax.jit(static_argnums=1)
def extract(states, horizon, noise=None):
    return jax.vmap(examples, in_axes=(0, None, 0))(states, horizon, noise)
