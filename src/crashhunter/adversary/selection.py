"""Selection from the current simulation frame."""

import jax.numpy as jnp
from waymax import datatypes as dt

from crashhunter.config import CP2AdversaryConfig


def local(vector, yaw):
    c, s = jnp.cos(yaw), jnp.sin(yaw)
    x, y = vector[..., 0], vector[..., 1]
    return jnp.stack([c * x + s * y, c * y - s * x], axis=-1)


def select_adversary(state, selection_radius_m=CP2AdversaryConfig.selection_radius_m):
    """Nearest valid non-ego vehicle in the adjacent strip (absolute ego
    lateral displacement 1.5–6 m) within radius, then nearest within radius,
    then nearest anywhere. Euclidean ties favor lower indices. Returns -1
    if no eligible vehicle exists.
    """
    m = state.object_metadata
    f = state.current_sim_trajectory
    e = jnp.argmax(m.is_sdc)
    ok = m.is_valid & ~m.is_sdc & f.valid[:, 0] & (m.object_types == dt.ObjectTypeIds.VEHICLE)
    delta = f.xy[:, 0] - f.xy[e, 0]
    d = jnp.linalg.norm(delta, axis=-1)
    y = jnp.abs(local(delta, f.yaw[e, 0])[:, 1])
    near = ok & (d <= selection_radius_m)
    adjacent = near & (y >= 1.5) & (y <= 6)
    mask = jnp.where(adjacent.any(), adjacent, jnp.where(near.any(), near, ok))
    return jnp.where(ok.any(), jnp.argmin(jnp.where(mask, d, jnp.inf)), -1)
