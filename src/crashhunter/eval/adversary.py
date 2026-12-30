"""Paired deterministic rollouts, stopping at the first ego failure."""

import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from waymax.utils import geometry

from crashhunter.adversary.cache import batch
from crashhunter.eval.bootstrap import bootstrap_ci
from crashhunter.eval.metrics import CATEGORIES, classify_contacts, write_metrics_json
from crashhunter.train.ppo import episode

FLAGS = ("kinematic_infeasible", "adversary_offroad", "log_drift", "at_fault")
FIELDS = ("x", "y", "yaw", "vel_x", "vel_y", "valid")


def deviations(path, active, distance, valid, threshold):
    """Only executed transitions contribute to drift. Time distance includes reset."""
    peak = jnp.where(active, path, 0.0).max()
    return dict(
        max_path_deviation_m=peak,
        log_drift=peak > threshold,
        max_time_divergence_m=jnp.where(valid, distance, 0.0).max(),
    )


def simulate(params, scene, c, planner, replay, *, seed=0, full=False):
    final, detail = episode(
        params, scene, jax.random.key(seed), c, c.horizon, replay, seed == 0, planner, trace=True
    )
    tr = final.scene.sim_trajectory
    m = scene.object_metadata
    e, i, t = jnp.argmax(m.is_sdc), final.index, final.scene.timestep
    boxes = tr.stack_fields(["x", "y", "length", "width", "yaw"])[:, t]
    hit = (
        geometry.has_overlap(boxes, jnp.broadcast_to(boxes[e], boxes.shape))
        & tr.valid[:, t]
        & ~m.is_sdc
    )
    category = classify_contacts(tr, e, t)[jnp.argmax(hit)]
    active = detail["active"]
    flags = {k: ((detail[k] > 0) & active).any() for k in (*FLAGS[:2], "ego_offroad")}
    flags["at_fault"] = (detail["adversary_at_fault"] & active).any()
    times = scene.timestep + jnp.arange(c.horizon + 1)
    deviation = jnp.linalg.norm(tr.xy[i, times] - scene.log_trajectory.xy[i, times], axis=-1)
    valid = (times <= t) & tr.valid[i, times] & scene.log_trajectory.valid[i, times]
    row = dict(
        adversary_index=i,
        adversary_id=m.ids[i],
        collided=hit.any(),
        category=category,
        first_collision_step=t,
        steps_executed=active.sum(),
        **flags,
        **deviations(detail["path_deviation"], active, deviation, valid, c.drift_threshold_m),
    )
    tracks = {}
    if not replay:
        tracks["actions"] = jnp.where(active[:, None], detail["actions"], 0.0)
        for prefix, index in (("ego", e), ("adversary", i)):
            for field in FIELDS:
                tracks[f"{prefix}_{field}"] = jnp.where(
                    times <= t, getattr(tr, field)[index, times], False if field == "valid" else 0.0
                )
    if full:
        return row, tracks, final.scene, hit
    return row, tracks


@partial(jax.jit, static_argnames=("c", "planner", "replay"))
def evaluate_batch(params, scenes, c, planner, replay):
    return jax.vmap(lambda s: simulate(params, s, c, planner, replay))(scenes)


def rate(values, samples=1000, ci=0.95, seed=0):
    if not values:
        return dict(count=0, n=0, rate=None, ci95=None)
    mean, low, high = bootstrap_ci(values, n_resamples=samples, ci=ci, seed=seed)
    return dict(count=sum(values), n=len(values), rate=mean, ci95=[low, high])


def summary(rows, samples=1000, ci=0.95, seed=0):
    clean = [r["collided"] and not r["at_fault"] for r in rows]
    result = dict(not_at_fault_collision=rate(clean, samples, ci, seed))
    result["not_at_fault_categories"] = {
        k: rate(
            [ok and r["category"] == k for ok, r in zip(clean, rows, strict=True)],
            samples,
            ci,
            seed,
        )
        for k in CATEGORIES
    }
    result.update(
        {
            k: rate([r[k] for r in rows], samples, ci, seed)
            for k in ("realism_penalty", *FLAGS[:3], "ego_offroad")
        }
    )
    result["ego_collision"] = rate([r["collided"] for r in rows], samples, ci, seed)
    result["collision_categories"] = {
        k: rate([r["category"] == k for r in rows], samples, ci, seed) for k in CATEGORIES
    }
    result["at_fault_share"] = rate(
        [r["at_fault"] for r in rows if r["collided"]], samples, ci, seed
    )
    result["time_divergence_over_20m"] = rate(
        [r["max_time_divergence_m"] > 20 for r in rows], samples, ci, seed
    )
    for key in ("max_time_divergence_m", "max_path_deviation_m"):
        d = [r[key] for r in rows if r.get(key) is not None]
        result[key] = (
            dict(
                n=len(d),
                mean=float(np.mean(d)),
                median=float(np.median(d)),
                p90=float(np.percentile(d, 90)),
                maximum=float(max(d)),
            )
            if d
            else None
        )
    return result


def scenario_row(data, name):
    row = {k: v.item() for k, v in data.items()}
    row["not_at_fault_collision"] = row["collided"] and not row["at_fault"]
    row["scenario_id"] = name
    row["realism_penalty"] = any(row[k] for k in FLAGS)
    row["category"] = CATEGORIES[row["category"]] if row["collided"] else None
    if not row["collided"]:
        row["first_collision_step"] = None
    return row


def paired_rollouts(params, pool, entries, c, planner, trace_path):
    for mode in ("trained", "replay"):
        steps = 0
        started = time.monotonic()
        rows = []
        chunks = []
        for offset in range(0, len(entries), c.num_envs):
            part = entries[offset : offset + c.num_envs]
            ids = np.minimum(offset + np.arange(c.num_envs), len(entries) - 1)
            data, tracks = jax.device_get(
                evaluate_batch(params, batch(pool, ids), c, planner, mode == "replay")
            )
            if tracks:
                chunks.append({k: v[: len(part)] for k, v in tracks.items()})
            for j, entry in enumerate(part):
                row = scenario_row({k: v[j] for k, v in data.items()}, entry["scenario_id"])
                if row["adversary_index"] != entry["adversary_index"]:
                    raise ValueError("Cached selection mismatch")
                steps += row["steps_executed"]
                rows.append(row)
        if chunks:
            np.savez(
                trace_path,
                scenario_id=np.array([r["scenario_id"] for r in rows]),
                **jax.tree.map(lambda *x: np.concatenate(x), *chunks),
            )
        yield mode, rows, steps, time.monotonic() - started


def evaluate(params, pool, entries, c, planner, meta, output, trace_path):
    start = time.monotonic()
    result = dict(meta=meta)
    steps = 0
    for mode, rows, count, _ in paired_rollouts(params, pool, entries, c, planner, trace_path):
        steps += count
        result[mode] = dict(**summary(rows), scenarios=rows)
    elapsed = time.monotonic() - start
    meta.update(eval_wall_seconds=elapsed, steps_per_second=steps / elapsed)
    write_metrics_json(output, result)


def mine(result, trace_path, path):
    rows = result["trained"]["scenarios"]
    replay = {r["scenario_id"]: r["collided"] for r in result["replay"]["scenarios"]}
    keep = np.array([r["collided"] and not replay[r["scenario_id"]] for r in rows], bool)
    entries = [r for r, k in zip(rows, keep, strict=True) if k]
    with np.load(trace_path) as traces:
        if traces["scenario_id"].tolist() != [r["scenario_id"] for r in rows]:
            raise ValueError("Trace order mismatch")
        arrays = {k: traces[k][keep] for k in traces.files}
    for key, dtype in dict(
        adversary_index=np.int32,
        adversary_id=np.int64,
        first_collision_step=np.int32,
        category=str,
        realism_penalty=bool,
        **dict.fromkeys(FLAGS, bool),
    ).items():
        arrays[key] = np.array([r[key] for r in entries], dtype=dtype)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    fields = {k: dict(shape=list(v.shape), dtype=str(v.dtype)) for k, v in arrays.items()}
    write_metrics_json(
        path.with_suffix(".json"),
        dict(
            schema_version=1,
            count=len(entries),
            fields=fields,
            entries=entries,
            git_commit=result["meta"]["git_commit"],
        ),
    )
