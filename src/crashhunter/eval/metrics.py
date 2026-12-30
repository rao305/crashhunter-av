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


CATEGORIES = ("ego_at_fault_front", "struck_from_behind", "side", "other")


def route_progress(state, anchor, end=None):
    """Measure from the initial frame to the last common valid frame.

    Keep the full valid logged denominator even if the simulation drops out.
    Prefer the endpoint on ties (loops or stationary tails).
    """
    ego = jnp.argmax(state.object_metadata.is_sdc)
    log, sim = state.log_trajectory, state.sim_trajectory
    times = jnp.arange(log.num_timesteps)
    valid = log.valid[ego] & (times >= anchor)
    if end is not None:
        valid &= times <= end
    last = jnp.max(jnp.where(valid & sim.valid[ego] & (times <= state.timestep), times, -1))
    pos = sim.xy[ego, last]
    arc, ends, _, _ = project(log.xy[ego], valid, pos)
    endpoint = log.xy[ego, jnp.max(jnp.where(valid, times, 0))]
    stationary = ends[-1] < 1.0
    fraction = jnp.where(jnp.all(pos == endpoint), 1.0, arc / jnp.maximum(ends[-1], 1e-8))
    return jnp.where(stationary, 1.0, jnp.where(last >= 0, fraction, 0.0)), stationary


def progression(state):
    if state.sdc_paths is not None:
        return metrics.ProgressionMetric().compute(state).value
    return route_progress(state, 0)[0]


def classify_contacts(tr, ego, t):
    """Classify box centres in ego axes. Side takes priority at half width.

    Require a longitudinal offset of at least a quarter ego length for
    front/rear and >0.1 m/s forward closing speed for a rear strike.
    """
    from waymax.utils import geometry

    yaw = tr.yaw[ego, t]
    forward = jnp.array([jnp.cos(yaw), jnp.sin(yaw)])
    offset = tr.xy[:, t] - tr.xy[ego, t]
    x = offset @ forward
    y = offset @ jnp.array([-forward[1], forward[0]])
    v = tr.vel_xy[:, t] @ forward
    threshold = tr.length[ego, t] / 4
    # Check contact with the corresponding half, including rotated boxes.
    boxes = tr.stack_fields(["x", "y", "length", "width", "yaw"])[:, t]
    half = boxes[ego].at[2].multiply(0.5)

    def touches(sign):
        box = half.at[:2].add(sign * threshold * forward)
        return geometry.has_overlap(boxes, jnp.broadcast_to(box, boxes.shape))

    return jnp.select(
        [
            jnp.abs(y) >= tr.width[ego, t] / 2,
            (x >= threshold) & touches(1),
            (x <= -threshold) & touches(-1) & (v > 0) & (v - v[ego] > 0.1),
        ],
        [2, 0, 1],
        default=3,
    )


def baseline_metrics(state, start):
    """Return fixed-size arrays for batched JAX evaluation."""
    from waymax.metrics.roadgraph import compute_signed_distance_to_nearest_road_edge_point
    from waymax.utils import geometry

    meta = state.object_metadata
    ego = jnp.argmax(meta.is_sdc)
    tr = state.sim_trajectory
    times = jnp.arange(tr.num_timesteps)
    horizon = (times >= start) & (times <= state.timestep)
    active = horizon & tr.valid[ego]
    boxes = tr.stack_fields(["x", "y", "length", "width", "yaw"])
    hits = geometry.has_overlap(boxes, jnp.broadcast_to(boxes[ego], boxes.shape))
    hits &= active & tr.valid & ~meta.is_sdc[:, None]
    first = jnp.argmax(hits.any(axis=0))
    corners = tr.bbox_corners[ego]
    xyz = jnp.concatenate(
        (corners, jnp.broadcast_to(tr.z[ego, :, None, None], (*corners.shape[:-1], 1))), axis=-1
    )
    distances = jax.lax.map(
        lambda points: compute_signed_distance_to_nearest_road_edge_point(
            points, state.roadgraph_points
        ).max(),
        xyz,
    )
    distances = jnp.where(active, distances, 0.0)
    outside = distances > 0
    off = jnp.argmax(outside)
    log_valid = state.log_trajectory.valid[ego]
    progress, stationary = route_progress(state, start - 1, state.timestep)
    log = state.log_trajectory
    drift = {}
    for seconds in (1, 2, 4):
        t = start - 1 + 10 * seconds
        offset = tr.xy[ego, t] - log.xy[ego, t]
        yaw = log.yaw[ego, t]
        drift[f"{seconds}s"] = dict(
            valid=(t <= state.timestep) & tr.valid[ego, t] & log_valid[t],
            position_m=jnp.linalg.norm(offset),
            lateral_m=offset @ jnp.array([-jnp.sin(yaw), jnp.cos(yaw)]),
        )
    return dict(
        drift=drift,
        collision=hits.any(),
        offroad=outside.any(),
        progress=jnp.clip(progress, 0, 1),
        stationary_log=stationary,
        valid_ego_steps=active.sum(),
        valid_log_ego_steps=(horizon & log_valid).sum(),
        steps_executed=state.timestep - start + 1,
        final_timestep=state.timestep,
        contacts=dict(
            hit=hits[:, first],
            category=classify_contacts(tr, ego, first),
            other_id=meta.ids,
            other_type=meta.object_types,
            other_speed=tr.speed[:, first],
        ),
        collision_detail=dict(timestep=first, ego_speed=tr.speed[ego, first]),
        offroad_detail=dict(
            timestep=off,
            max_signed_distance=distances.max(),
            ego_speed=tr.speed[ego, off],
            ego_valid=tr.valid[ego, off],
            log_ego_valid=log_valid[off],
        ),
    )


def scenario_record(batch, i):
    """Retain all simultaneous contacts, using first object slot for summary counts."""
    row = jax.tree.map(lambda a: a[i].tolist(), batch)
    row["drift"] = {k: v for k, v in row["drift"].items() if v.pop("valid")}
    contacts = row.pop("contacts")
    if row["collision"]:
        objects = []
        for j, hit in enumerate(contacts.pop("hit")):
            if hit:
                obj = {k: v[j] for k, v in contacts.items()}
                obj["category"] = CATEGORIES[obj["category"]]
                objects.append(obj)
        row["collision_detail"].update(objects=objects, category=objects[0]["category"])
    else:
        del row["collision_detail"]
    if not row["offroad"]:
        del row["offroad_detail"]
    return row
