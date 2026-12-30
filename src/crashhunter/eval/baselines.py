"""Evaluate three planners on the same held-out scenes."""

import argparse
import hashlib
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from waymax import datatypes

from crashhunter.config import CP1PlannerConfig
from crashhunter.data.manifests import DATASET, ensure_gcs, load_manifest
from crashhunter.data.womd import batches, scenes
from crashhunter.env.rollout import rollout
from crashhunter.eval.bootstrap import bootstrap_ci
from crashhunter.eval.metrics import (
    CATEGORIES,
    baseline_metrics,
    scenario_record,
    write_metrics_json,
)
from crashhunter.features import MODEL, examples
from crashhunter.planners import bc
from crashhunter.planners.idm import make_idm_planner
from crashhunter.planners.tracking import Tracker, control
from crashhunter.utils.gcp_credentials import cleanup_credentials, setup_credentials
from crashhunter.utils.revision import git_sha

CHECKPOINT = Path("checkpoints/cp1.msgpack")
OUTPUT = Path("results/cp1_baselines.json")
VALIDATION = Path("manifests/validation.json")


def distribution(values):
    values = np.asarray(values)
    q = np.quantile(values, [0.25, 0.5, 0.75, 0.9])
    return dict(n=len(values), mean=float(values.mean()), p25=q[0], median=q[1], p75=q[2], p90=q[3])


def open_loop(state, horizon, predict, tracker):
    x, y, mask, _ = examples(state, horizon)
    pred = predict(x)
    error = jnp.linalg.norm(pred - y, axis=-1)
    times = state.timestep + jnp.arange(horizon)
    log = state.log_trajectory
    ego = jnp.argmax(state.object_metadata.is_sdc)

    def compare(t, points):
        expert = MODEL.inverse(log, state.object_metadata, t)
        return jnp.abs(
            control(points, log.speed[ego, t], tracker) - expert.data[ego]
        ), expert.valid[ego, 0]

    delta, valid = jax.vmap(compare)(times, pred)
    return dict(
        ade_m=((error * mask).sum(-1) / jnp.maximum(mask.sum(-1), 1), mask.any(-1)),
        fde_m=(error[:, -1], mask[:, -1]),
        accel_mae_m_s2=(delta[:, 0], valid),
        curvature_mae_per_m=(delta[:, 1], valid),
    )


def summarize(rows):
    result = {}
    for metric in ("collision", "offroad", "progress"):
        values = [row[metric] for row in rows]
        mean, low, high = bootstrap_ci(values)
        entry = {"ci95": [low, high], "n": len(values)}
        if metric == "progress":
            entry.update(mean=mean)
        else:
            entry.update(rate=mean, count=sum(values))
        result[metric] = entry
    categories = {}
    for category in CATEGORIES:
        flags = [r.get("collision_detail", {}).get("category") == category for r in rows]
        rate, low, high = bootstrap_ci(flags)
        categories[category] = dict(n=len(rows), count=sum(flags), rate=rate, ci95=[low, high])
    result["collision_categories"] = categories
    result["drift"] = {}
    for key in ("1s", "2s", "4s"):
        samples = [r["drift"][key] for r in rows if key in r["drift"]]
        if samples:
            result["drift"][key] = {k: distribution([s[k] for s in samples]) for k in samples[0]}
    return result


def evaluate(iterator, checkpoint, output, manifest_sha, cfg):
    clock = time.perf_counter()
    ego_action = make_idm_planner(**asdict(cfg.idm))
    started = datetime.now(UTC)
    loaded = bc.load(checkpoint)
    policy = bc.planner(loaded)
    predict = bc.predictor(loaded)
    tracker = Tracker(**loaded["spec"]["tracker"])
    diagnostics = {}
    horizon = cfg.data.horizon

    def run(state):
        start = state.timestep + 1
        replay = jax.lax.fori_loop(
            0, horizon, lambda _, s: datatypes.update_state_by_log(s, 1), state
        )
        return dict(
            open_loop=open_loop(state, horizon, predict, tracker),
            log_replay=baseline_metrics(replay, start),
            idm=baseline_metrics(rollout(state, horizon, ego_action), start),
            bc=baseline_metrics(rollout(state, horizon, policy), start),
        )

    simulate = jax.jit(jax.vmap(run))
    rows = {name: [] for name in ("log_replay", "idm", "bc")}
    for ids, states in batches(iterator, cfg.scene_batch):
        initial = jax.device_get(states.timestep)
        if (initial + horizon >= states.log_trajectory.num_timesteps).any():
            raise ValueError("Incomplete rollout: horizon exceeds log")
        results = jax.device_get(simulate(states))
        for key, (values, valid) in results.pop("open_loop").items():
            diagnostics.setdefault(key, []).extend(values[valid].tolist())
        for name, metrics in results.items():
            for i, key in enumerate(ids):
                row = scenario_record(metrics, i)
                if (
                    row["steps_executed"] != horizon
                    or row["final_timestep"] != int(initial[i]) + horizon
                ):
                    raise ValueError(f"Incomplete rollout {name} {key}")
                rows[name].append(dict(scenario_id=key, **row))
    n = len(rows["bc"])
    if n != cfg.data.num_val_scenarios:
        raise ValueError("Unexpected validation count")
    summary = {name: summarize(records) for name, records in rows.items()}
    summary["bc"]["open_loop"] = {k: distribution(v) for k, v in diagnostics.items() if v}
    elapsed = time.perf_counter() - clock
    meta = dict(
        eval_wall_seconds=elapsed,
        steps_per_second=n * horizon * len(rows) / elapsed,
        dataset=DATASET,
        split=cfg.data.val_split,
        manifest_sha256=manifest_sha,
        N=n,
        configs=dict(
            bc=dict(**cfg.to_dict(), checkpoint_spec=loaded["spec"]),
            idm=dict(
                **asdict(cfg.idm), dynamics="StateDynamics", lookahead_from_current_position=False
            ),
            log_replay={},
        ),
        checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
        git_commit=git_sha(),
        started=started.isoformat(),
        finished=datetime.now(UTC).isoformat(),
        devices=list(map(str, jax.devices())),
    )
    write_metrics_json(output, dict(meta=meta, planners=summary, scenarios=rows))


def run_validation(cfg, manifest=VALIDATION, checkpoint=CHECKPOINT, output=OUTPUT):
    split = cfg.data.val_split
    m = load_manifest(manifest, split, cfg.data)
    evaluate(scenes(split, manifest, cfg.data), checkpoint, output, m["sha256"], cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=VALIDATION)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    path = setup_credentials()
    if path is None:
        raise SystemExit("Missing pod credentials")
    try:
        ensure_gcs()
        run_validation(CP1PlannerConfig(), **vars(args))
    finally:
        cleanup_credentials(path)


if __name__ == "__main__":
    main()
