"""Paired CP3 comparisons on disjoint held-out and seen populations."""

import time
from dataclasses import asdict

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import binomtest

from crashhunter.adversary import cache, rewards
from crashhunter.env.rollout import rollout
from crashhunter.eval import adversary, baselines, metrics
from crashhunter.eval.bootstrap import bootstrap_ci


def split(entries, bank_ids, holdout=frozenset()):
    ids = [e["scenario_id"] for e in entries]
    if (
        len(set(ids)) != len(ids)
        or bank_ids & holdout
        or not (bank_ids | holdout) <= {e["scenario_id"] for e in entries if e["candidate"]}
    ):
        raise ValueError("Invalid validation/bank IDs")
    groups = dict(held_out=[], seen_bank=[])
    if holdout:
        groups["held_out_bank"] = []
    for i, name in enumerate(ids):
        if name in holdout:
            groups["held_out_bank"].append(i)
        elif name in bank_ids:
            groups["seen_bank"].append(i)
        else:
            groups["held_out"].append(i)
    return groups


def discordance(bc, robust):
    bc_only = int((bc > robust).sum())
    robust_only = int((robust > bc).sum())
    n = bc_only + robust_only
    return dict(
        bc_only=bc_only,
        robust_only=robust_only,
        mcnemar_p=binomtest(bc_only, n).pvalue if n else 1.0,
    )


def estimate(x, c):
    mean, lo, hi = bootstrap_ci(
        x, n_resamples=c.bootstrap_samples, ci=c.ci_level, seed=c.bootstrap_seed
    )
    return dict(mean=mean, ci95=[lo, hi], n=len(x))


def tolerance(normal, limits):
    checks = {}
    for key, limit in asdict(limits).items():
        progress = key == "progress"
        field = "mean" if progress else "rate"
        base = normal["bc"][key][field]
        value = normal["robust"][key][field]
        bound = base - limit if progress else base + limit
        checks[key] = dict(
            bc=base,
            robust=value,
            bound=bound,
            passed=value >= bound if progress else value <= bound,
            paired_difference=normal["paired_difference"][key],
        )
    return dict(checks=checks, passed=all(x["passed"] for x in checks.values()))


def simulate(scene, params, planner, a):
    if params is None:
        final = rollout(scene, a.horizon, planner)
        row = metrics.baseline_metrics(final, scene.timestep + 1)
        t = row["collision_detail"]["timestep"]
        partner = jnp.argmax(row["contacts"]["hit"])
        fault = rewards.adversary_at_fault(final.replace(timestep=t), partner, scene.timestep)
        row["not_at_fault_collision"] = row["collision"] & ~fault
        return row
    row, _, final, _ = adversary.simulate(params, scene, a, planner, False, full=True)
    row["progress"] = metrics.route_progress(final, scene.timestep)[0]
    return row


def done_criteria(pairs, tolerance_passed, ci_level=0.95):
    """Top-level pass verdict from adversarial paired comparisons.

    ``pairs`` maps each adversarial mode to its not-at-fault ego collision
    rate paired difference estimate (robust minus BC), each with ``mean`` and
    ``ci95``. Robust beats BC in a mode when the upper bound of that paired
    confidence interval is below zero. Overall pass requires beating BC in
    both adversarial modes and passing the held-out normal tolerance check.
    """
    modes = {}
    for mode in ("frozen_adversary", "retrained_adversary"):
        paired = pairs[mode]
        difference = paired["mean"]
        lo, hi = paired["ci95"]
        modes[mode] = dict(difference=difference, ci95=[lo, hi], beats=bool(hi < 0))
    definition = (
        f"Robust beats BC in an adversarial mode when the upper bound of the paired "
        f"{ci_level:.0%} confidence interval on the not-at-fault ego collision rate "
        "difference (robust minus BC) is below zero. Overall pass requires beating BC "
        "in both the frozen_adversary and retrained_adversary modes and passing the "
        "held-out normal tolerance check."
    )
    return dict(
        definition=definition,
        modes=modes,
        tolerance_passed=bool(tolerance_passed),
        passed=all(modes[m]["beats"] for m in modes) and tolerance_passed,
    )


def compare(pool, entries, indices, params, simulate_batch, a, c, bank_report=False):
    normal = params is None
    result = dict(N=len(indices))
    values = {}
    for name, run in simulate_batch.items():
        rows = []
        for start in range(0, len(indices), a.num_envs):
            part = indices[start : start + a.num_envs]
            ids = np.pad(part, (0, a.num_envs - len(part)), mode="edge")
            data = jax.device_get(run(cache.batch(pool, ids), params))
            for j, i in enumerate(part):
                entry = entries[i]
                if normal:
                    row = metrics.scenario_record(data, j)
                    row.update(collided=row["collision"], ego_offroad=row["offroad"])
                else:
                    row = adversary.scenario_row(
                        {k: v[j] for k, v in data.items()}, entry["scenario_id"]
                    )
                    if row["adversary_index"] != entry["adversary_index"]:
                        raise ValueError("Cached selection mismatch")
                rows.append(row)
        if normal:
            summary = baselines.summarize(rows)
            summary["ego_collision"] = summary.pop("collision")
            summary["ego_offroad"] = summary.pop("offroad")
            summary["not_at_fault_collision"] = adversary.rate(
                [r["not_at_fault_collision"] for r in rows],
                c.bootstrap_samples,
                c.ci_level,
                c.bootstrap_seed,
            )
        else:
            summary = adversary.summary(rows, c.bootstrap_samples, c.ci_level, c.bootstrap_seed)
            for k in ("max_path_deviation_m", "max_time_divergence_m"):
                summary[k].update(estimate([r[k] for r in rows], c))
        values[name] = {
            key: np.array([r[field] for r in rows], float)
            for key, field in dict(
                ego_collision="collided",
                ego_offroad="ego_offroad",
                progress="progress",
                not_at_fault_collision="not_at_fault_collision",
            ).items()
        }
        summary["progress"] = estimate(values[name]["progress"], c)
        result[name] = summary
    result["paired_difference"] = {
        k: estimate(v - values["bc"][k], c) for k, v in values["robust"].items()
    }
    if not normal or bank_report:
        result["primary"] = {
            "not_at_fault_collision": {
                "bc": result["bc"]["not_at_fault_collision"],
                "robust": result["robust"]["not_at_fault_collision"],
                "paired_difference": result["paired_difference"]["not_at_fault_collision"],
            }
        }
    if bank_report:
        result["primary"]["not_at_fault_collision"].update(
            discordance(
                values["bc"]["not_at_fault_collision"], values["robust"]["not_at_fault_collision"]
            )
        )
    return result


def evaluate(
    pool, entries, bank_ids, planners, frozen, retrained, c, a, meta, output, holdout=frozenset()
):
    start = time.monotonic()
    runs = {
        name: jax.jit(
            jax.vmap(
                lambda scene, p, planner=planner: simulate(scene, p, planner, a), in_axes=(0, None)
            )
        )
        for name, planner in planners.items()
    }
    result = dict(meta=meta)
    for group, ids in split(entries, bank_ids, holdout).items():
        candidates = [i for i in ids if entries[i]["candidate"]]
        result[group] = {}
        for mode, params in dict(
            normal=None, frozen_adversary=frozen, retrained_adversary=retrained
        ).items():
            if mode == "retrained_adversary" and params is None:
                result[group][mode] = dict(skipped=True)
                continue
            subset = ids if params is None else candidates
            print(group, mode, len(subset), flush=True)
            result[group][mode] = compare(
                pool, entries, subset, params, runs, a, c, group == "held_out_bank"
            )
    result["tolerance"] = tolerance(result["held_out"]["normal"], c.tolerance)
    if retrained is None:
        result["done_criteria"] = dict(passed=False, reason="retrained adversary not run")
    else:
        result["done_criteria"] = done_criteria(
            {
                mode: result["held_out"][mode]["paired_difference"]["not_at_fault_collision"]
                for mode in ("frozen_adversary", "retrained_adversary")
            },
            result["tolerance"]["passed"],
            c.ci_level,
        )
    meta.update(
        excluded_bank_ids=len(bank_ids) + len(holdout),
        held_out_bank_N=len(holdout),
        N={k: v["N"] for k, v in result["held_out"].items() if "N" in v},
        seen_bank_N=len(bank_ids),
        eval_wall_seconds=time.monotonic() - start,
    )
    metrics.write_metrics_json(output, result)
