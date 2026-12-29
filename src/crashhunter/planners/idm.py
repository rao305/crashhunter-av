"""Convert Waymax IDM velocity targets to ego bicycle controls."""

import jax
import jax.numpy as jnp
from waymax import agents, dynamics

MODEL = dynamics.InvertibleBicycleModel()


def make_idm_planner(desired_vel: float = 10.0, *, lookahead_m: int = 10):
    """Build an ego action function with a target speed in m/s and one lookahead point per meter."""
    policy = agents.IDMRoutePolicy(
        is_controlled_func=lambda s: s.object_metadata.is_sdc,
        desired_vel=desired_vel,
        additional_lookahead_distance=float(lookahead_m),
        additional_lookahead_points=lookahead_m,
    )

    def action_fn(state):
        current = state.current_sim_trajectory
        target = policy.update_trajectory(state)
        next_frame = current.replace(
            x=target.x,
            y=target.y,
            yaw=target.yaw,
            vel_x=target.vel_x,
            vel_y=target.vel_y,
            valid=target.valid,
        )
        pair = jax.tree.map(lambda a, b: jnp.concatenate((a, b), axis=-1), current, next_frame)
        action = MODEL.inverse(pair, state.object_metadata, 0)
        return action.replace(valid=action.valid & state.object_metadata.is_sdc[:, None])

    return action_fn


ego_action = make_idm_planner()
