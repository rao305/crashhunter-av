"""Aggregate Waymax ego metrics over an unbatched simulation history."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
from waymax import metrics
from waymax.metrics.comfort import KinematicsInfeasibilityMetric

from crashhunter.features import project


@jax.jit
def _aggregate(state, start_step):
    ego = jnp.argmax(state.object_metadata.is_sdc)
    times = jnp.arange(state.sim_trajectory.num_timesteps)
    active = (times >= start_step) & (times <= state.timestep)

    def measure(t):
        frame = state.replace(timestep=t)
        return tuple(
            metric.compute(frame)
            for metric in (
                metrics.OverlapMetric(),
                metrics.OffroadMetric(),
                KinematicsInfeasibilityMetric(),
                metrics.LogDivergenceMetric(),
            )
        )

    overlap, offroad, kinematic, drift = jax.lax.map(measure, times)

    def values(result):
        return jnp.where(active & result.valid[:, ego], result.value[:, ego], 0)

    def mean(result, mask):
        valid = active & mask & result.valid[:, ego]
        return jnp.sum(jnp.where(valid, result.value[:, ego], 0)) / jnp.maximum(valid.sum(), 1)

    progress = progression(state)
    return dict(
        collision=values(overlap).any(),
        offroad=values(offroad).any(),
        sdc_progression=progress,
        progress_fraction=jnp.clip(progress, 0, 1),
        kinematic_infeasibility=(values(kinematic) * (times > 0)).any(),
        kinematic_infeasibility_rate=mean(kinematic, times > 0),
        log_divergence=mean(drift, True),
    )


def compute_metrics(state, start_step=0) -> dict[str, float | bool]:
    """Include start_step through the current frame. Progress is relative to the full log."""
    if not 0 <= start_step <= int(state.timestep):
        raise ValueError("Empty or invalid metric interval")
    return {name: value.item() for name, value in _aggregate(state, start_step).items()}


def write_metrics_json(path, metrics):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")


def progression(state):
    """Without paths use final projection / full valid logged arc, zero for stationary logs."""
    if state.sdc_paths is not None:
        return metrics.ProgressionMetric().compute(state).value
    ego = jnp.argmax(state.object_metadata.is_sdc)
    log = state.log_trajectory
    arc, ends, _, _ = project(
        log.xy[ego], log.valid[ego], state.sim_trajectory.xy[ego, state.timestep]
    )
    return arc / jnp.maximum(ends[-1], 1e-8)


def baseline_metrics(state, start):
    """Compute only the ego road-edge distances, avoiding all-object map queries."""
    from waymax.metrics.roadgraph import is_offroad

    ego = jnp.argmax(state.object_metadata.is_sdc)

    def measure(t):
        tr = state.replace(timestep=t).current_sim_trajectory
        overlap = metrics.OverlapMetric().compute_overlap(tr)
        single = jax.tree.map(lambda a: a[ego, None, :], tr)
        active = (t >= start) & (t <= state.timestep) & tr.valid[ego, 0]
        return active & (overlap.value[ego] > 0), active & is_offroad(
            single, state.roadgraph_points
        )[0]

    collision, offroad = jax.lax.map(measure, jnp.arange(state.log_trajectory.num_timesteps))
    return dict(
        collision=collision.any(),
        offroad=offroad.any(),
        progress=jnp.clip(progression(state), 0, 1),
    )
