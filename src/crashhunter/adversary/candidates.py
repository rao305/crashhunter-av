"""Select once on the logged start frame. Never substitute another vehicle."""

from functools import partial

import jax
import jax.numpy as jnp

from crashhunter.adversary.selection import select_adversary

REASONS = ("qualified", "ego_invalid", "no_vehicle", "too_far", "invalid_horizon", "stationary")


@partial(jax.jit, static_argnames=("horizon",))
def inspect_candidate(scene, horizon=80):
    log = scene.log_trajectory
    ego = jnp.argmax(scene.object_metadata.is_sdc)
    i = select_adversary(scene.replace(sim_trajectory=log, timestep=jnp.array(10)), 30)
    distance = jnp.linalg.norm(log.xy[i, 10] - log.xy[ego, 10])
    speed = log.speed[i, 10 : 11 + horizon]
    valid = log.valid[i, 10 : 11 + horizon]
    reason = jnp.select(
        [
            ~log.valid[ego, 10],
            i < 0,
            distance > 30,
            (valid.size != horizon + 1) | ~valid.all(),
            ~((speed[0] >= 1) | (speed[1:].mean() >= 1)),
        ],
        list(range(1, len(REASONS))),
        default=0,
    )
    return reason == 0, reason, i


def candidate(scene, horizon=80):
    ok, reason, _ = inspect_candidate(scene, horizon)
    return bool(ok), REASONS[int(reason)]
