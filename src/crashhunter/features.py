"""Shared BC observations. Only route geometry may use the future log."""

import jax
import jax.numpy as jnp
from waymax import dynamics

MODEL = dynamics.InvertibleBicycleModel()

SCALE = jnp.array([2.0, 0.03])
WIDTH = 10 * 9 + 16 * 9 + 128 * 6 + 16 * 2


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


def features(state):
    tr = state.sim_trajectory
    ego = jnp.argmax(state.object_metadata.is_sdc)
    t = state.timestep
    origin = tr.xy[ego, t]
    yaw = tr.yaw[ego, t]
    c, s = jnp.cos(yaw), jnp.sin(yaw)
    rotation = jnp.array([[c, -s], [s, c]])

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
    return jnp.concatenate(
        (
            history,
            objects,
            jnp.where(ok[:, None], points, 0).ravel(),
            ((ahead - origin) @ rotation / 30).ravel(),
        )
    )


def expert(state, t):
    a = MODEL.inverse(state.log_trajectory, state.object_metadata, t)
    ego = jnp.argmax(state.object_metadata.is_sdc)
    speed = state.log_trajectory.speed[ego]
    moving = (speed[t] >= 1.0) & (speed[t + 1] >= 1.0)
    return a.data[ego] / SCALE, a.valid[ego, 0] & moving


def examples(state, horizon):
    logged = state.replace(sim_trajectory=state.log_trajectory)

    def sample(t):
        target, valid = expert(state, t)
        return features(logged.replace(timestep=t)), target, valid

    return jax.vmap(sample)(state.timestep + jnp.arange(horizon))


extract = jax.jit(jax.vmap(examples, in_axes=(0, None)), static_argnums=1)
