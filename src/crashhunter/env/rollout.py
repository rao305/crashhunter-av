"""Closed-loop ego simulation with logged traffic."""

from functools import partial

import jax
import jax.numpy as jnp
from waymax import config, env

from crashhunter.features import MODEL
from crashhunter.planners.idm import ego_action


@partial(jax.jit, static_argnames=("planner",))
def rollout(state, steps=None, planner=ego_action):
    """Advance an unbatched state using planner(state) for ego controls."""
    environment = env.BaseEnvironment(
        getattr(planner, "dynamics", MODEL),
        config.EnvironmentConfig(
            max_num_objects=state.num_objects, controlled_object=config.ObjectType.SDC
        ),
    )
    count = (
        state.remaining_timesteps
        if steps is None
        else jnp.clip(steps, 0, state.remaining_timesteps)
    )
    return jax.lax.fori_loop(0, count, lambda _, s: environment.step(s, planner(s)), state)
