"""Offline CP3 run-one diagnosis. Rates and intervals are fractions unless marked pp."""

import os

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from crashhunter.config import CP3Config, cp2_real_config
from crashhunter.eval.cp2_bank import read_bank
from crashhunter.eval.metrics import write_metrics_json
from crashhunter.features import STRIDE, WAYPOINTS
from crashhunter.fixtures.synthetic_scenes import SCENES, batch_scenes, make_scene
from crashhunter.planners import bc, tracking
from crashhunter.train import ppo, robust

ROOT = Path("/workspace/crashhunter-artifacts")
RUN = ROOT / "cp3-run1/extracted"
OUT = Path("runs/cp3-diag")
EVENT = "not_at_fault_collision"


def windows(history, c):
    keys = [
        "kl",
        "actor",
        "critic",
        "loss",
        "entropy",
        "reward",
        "progress",
        "collision_not_at_fault",
        "collision_at_fault",
        "offroad",
        "jerk",
        "lateral",
        "deviation",
    ]
    data = np.array([[r[k] for k in keys] for r in history])
    groups = {
        "first200": data[:200],
        **{f"D{i}": v for i, v in enumerate(np.array_split(data, 10), 1)},
        "last200": data[-200:],
    }
    stats = {}
    for label, block in groups.items():
        v = dict(zip(keys, block.mean(0).tolist(), strict=True))
        v.update(
            weighted_kl=c.kl_coef * v["kl"],
            collision_reward=-c.collision_cost * v["collision_not_at_fault"],
            offroad_rate=-v["offroad"] / c.offroad_cost,
        )
        stats[label] = v
    slopes = {
        k: float(np.polyfit(np.arange(len(data)) / 1000, data[:, keys.index(k)], 1)[0])
        for k in ("collision_not_at_fault", "offroad")
    }
    slopes["offroad_rate"] = -slopes["offroad"] / c.offroad_cost
    return stats, slopes


def replay(c, n, size, iterations):
    rng = np.random.default_rng(c.seed)
    counts = np.zeros(size, dtype=int)
    for _ in range(iterations):
        ids, live, _ = robust.mix(rng, c, n, size)
        assert not live[ids >= n].any()
        np.add.at(counts, ids[ids >= n] - n, 1)
    return counts.tolist()


def power(n):
    """All BC collide. Exact percentile bootstrap via its binomial distribution."""

    def cdf(k, p):
        return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))

    def root(k, target):
        lo, hi = 0.0, 1.0
        for _ in range(55):
            mid = (lo + hi) / 2
            if cdf(k, mid) > target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    table = []
    for k in range(n + 1):
        exact = [root(k - 1, 0.975) if k else 0.0, root(k, 0.025) if k < n else 1.0]
        boot = [next(i / n for i in range(n + 1) if cdf(i, k / n) >= q) for q in (0.025, 0.975)]
        table.append(
            dict(
                avoided=k,
                exact=exact,
                bootstrap=boot,
                exact_half=(exact[1] - exact[0]) / 2,
                bootstrap_half=(boot[1] - boot[0]) / 2,
            )
        )
    return dict(
        mcnemar=next(k for k in range(n + 1) if 2 ** (1 - k) < 0.05),
        bootstrap=next(r["avoided"] for r in table if r["bootstrap"][0] > 0),
        intervals=table,
    )


def digest(name):
    return hashlib.sha256(name.encode()).hexdigest()


def split(rows):
    groups = defaultdict(list)
    for name, r in rows.items():
        groups[r["category"], r["steps"] // 10].append(name)
    quota = {g: 30 * len(v) / len(rows) for g, v in groups.items()}
    take = {g: int(q) for g, q in quota.items()}
    for g in sorted(groups, key=lambda g: (take[g] - quota[g], g))[: 30 - sum(take.values())]:
        take[g] += 1
    held = {s for g, v in groups.items() for s in sorted(v, key=digest)[: take[g]]}
    return dict(
        train=sorted(rows.keys() - held),
        held_out_bank=sorted(held),
        method="Category x floor(seconds), largest remainder, lowest SHA256(scenario_id)",
    )


def bank(path, c, iters):
    idx, a = read_bank(path)
    old = {
        r["scenario_id"]: r
        for r in json.loads((ROOT / "cp2-run2/cp2_adversary.json").read_text())["trained"][
            "scenarios"
        ]
    }
    train, val = [
        json.loads((RUN / f"cache/{s}/index.json").read_text()) for s in ("training", "validation")
    ]
    n = len(train["entries"])
    assert n == train["qualified"]
    lookup = {e["scenario_id"]: i for i, e in enumerate(idx["entries"])}
    rows = {}
    # cache.selected yields validation order, independent of the NPZ order.
    for e in val["entries"]:
        name = e["scenario_id"]
        if name not in lookup:
            continue
        i = lookup[name]
        r = idx["entries"][i]
        o = old[name]
        for key in ("adversary_index", "adversary_id", "first_collision_step"):
            assert r[key] == a[key][i] == o[key]
        assert e["adversary_index"] == r["adversary_index"] and e["candidate"]
        assert not r["at_fault"] and not a["at_fault"][i]
        steps = r["first_collision_step"] - 10
        assert steps == o["steps_executed"] and r["category"] == o["category"]
        rows[name] = dict(
            steps=steps,
            category=r["category"],
            original_fault=o["at_fault"],
            filtered_fault=r["at_fault"],
        )
    assert len(rows) == len(lookup) == 97
    counts = replay(c, n, len(rows), iters)
    for row, count in zip(rows.values(), counts, strict=True):
        row["appearances"] = count
    write_metrics_json(OUT / "bank_split.json", split(rows))
    t = np.array([r["steps"] for r in rows.values()])
    return dict(
        pool=n,
        total=sum(counts),
        counts=np.percentile(counts, [0, 50, 100]).tolist(),
        steps_quartiles=np.percentile(t, [0, 25, 50, 75, 100]).tolist(),
        under_1s=int(sum(t < 10)),
        under_2s=int(sum(t < 20)),
        original_fault=sum(r["original_fault"] for r in rows.values()),
        categories=Counter(r["category"] for r in rows.values()),
        rows=rows,
    )


def norm(tree):
    return math.sqrt(
        sum(float(np.square(np.asarray(x, dtype=float)).sum()) for x in jax.tree.leaves(tree))
    )


def probe(c, base, params, repeats):
    """One on-policy minibatch at ratio one, independent random terminal rewards."""
    model = bc.Policy(tuple(base["spec"]["hidden_sizes"]))
    x = jnp.repeat(jnp.stack([robust.features(make_scene(k)) for k in SCENES]), repeats, axis=0)
    n = len(x)

    def mean(p):
        return model.apply({"params": p}, x).reshape(n, -1)

    ref = mean(base["params"])
    p, ls = params["mean"], jnp.asarray(params["log_std"])
    mu = mean(p)
    k1, k2 = jax.random.split(jax.random.key(c.seed))
    z = mu + jnp.exp(ls) * jax.random.normal(k1, mu.shape)
    logp = ppo.log_prob(z, mu, ls)
    mask = jnp.ones((1, n), bool)
    adv = ppo.advantages(
        dict(
            mask=mask,
            done=mask,
            reward=jax.random.normal(k2, mask.shape),
            value=jnp.zeros(mask.shape),
        ),
        c,
    )["adv"][0]

    def actor(w):
        ratio = jnp.exp(ppo.log_prob(z, mean(w), ls) - logp)
        return -jnp.mean(ratio * adv)

    def penalty(w):
        return c.kl_coef * robust.kl(mean(w), ls, ref, c.sigma0).mean()

    a, b = [norm(jax.grad(fn)(p)) for fn in (actor, penalty)]
    return dict(
        n=n,
        actor=a,
        weighted_kl=b,
        ratio=b / a,
        fixture_kl=float(penalty(p) / c.kl_coef),
        method=probe.__doc__,
    )


def movement(c, path, last):
    base = bc.load(path)
    params = serialization.msgpack_restore((RUN / "checkpoints/cp3.msgpack").read_bytes())["params"]
    initial = base["params"]
    diff = jax.tree.map(np.subtract, params["mean"], initial)
    rel = {k: norm(diff[k]) / norm(v) for k, v in initial.items()}
    rel["total"] = norm(diff) / norm(initial)
    ls = params["log_std"]
    dims = ls.size
    scale = float(robust.kl(0.0, ls, 0.0, c.sigma0))
    return dict(
        relative_l2=rel,
        log_std=ls.tolist(),
        initial_log_std=math.log(c.sigma0),
        initial_entropy=dims * math.log(c.sigma0 * math.sqrt(2 * math.pi * math.e)),
        scale_kl=scale,
        final_logged_kl=last["kl"],
        final_logged_entropy=last["entropy"],
        rms_coordinate_m=c.sigma0 * math.sqrt(2 * (last["kl"] - scale) / dims),
        synthetic=probe(c, base, params, 32),
        synthetic_unmasked=probe(
            c, base, params, c.num_envs * c.horizon // c.minibatches // len(SCENES)
        ),
    )


def comparisons(stats, c):
    res = json.loads((RUN / "results/cp3_robust.json").read_text())
    held = res["held_out"]
    priors = {}
    for w, policy in (("first200", "bc"), ("last200", "robust")):
        row = stats[w]
        normal, live = [held[m][policy] for m in ("normal", "frozen_adversary")]
        _, _, counts = robust.mix(np.random.default_rng(c.seed), c, 1, 1)
        f = {k: v / c.num_envs for k, v in counts.items()}
        prior = dict(max_bank_fault=row["collision_at_fault"] / f["bank"])
        for key, rate in (
            (EVENT, row["collision_not_at_fault"]),
            ("ego_collision", row["collision_not_at_fault"] + row["collision_at_fault"]),
            ("ego_offroad", row["offroad_rate"]),
        ):
            x, y = normal[key]["rate"], live[key]["rate"]
            prior[key] = dict(
                normal=x,
                live=y,
                observed=rate,
                implied_bank=(rate - f["normal"] * x - f["live"] * y) / f["bank"],
                min_nonbank=max(0, (rate - f["bank"]) / (1 - f["bank"])),
            )
        priors[w] = prior
    modes = {}
    for mode, v in held.items():
        pair = v["paired_difference"][EVENT]
        lo, hi = pair["ci95"]
        half = (hi - lo) / 2
        modes[mode] = dict(
            n=v["N"],
            bc=v["bc"][EVENT]["rate"],
            robust=v["robust"][EVENT]["rate"],
            paired=pair,
            half_width=half,
            net_to_exceed_half=math.floor(half * v["N"] + 1e-8) + 1,
            projected_half_2000=half * math.sqrt(v["N"] / 2000),
            seen={p: res["seen_bank"][mode][p][EVENT]["count"] for p in ("bc", "robust")},
        )
    return dict(
        priors=priors,
        modes=modes,
        assumption="Deterministic held-out BC then robust proxy normal/live (frozen). Out-of-range bank residuals reject these proxies. Projection holds discordance fixed.",
    )


def exploration():
    """Offline paired fixture checks only. No training or artifact writes."""
    checkpoint = bc.load(ROOT / "cp1-run3/checkpoints/cp1.msgpack")
    spec = checkpoint["spec"]
    tracker = tracking.Tracker(**spec["tracker"])
    model = bc.Policy(tuple(spec["hidden_sizes"]))
    noise = jax.random.normal(jax.random.key(0), (2000, WAYPOINTS, 2))
    commands = jax.jit(jax.vmap(lambda p, v: tracking.control(p, v, tracker), (0, None)))
    print("speed sigma mean_bias p95_bias stop_fraction accel abs_curvature")
    for speed in (0, 1, 2, 5, 10, 15):
        mean = jnp.arange(1, WAYPOINTS + 1)[:, None] * jnp.array([speed * STRIDE / 10, 0])
        for sigma in (0, 0.05, 0.1, 0.2, 0.3):
            points = mean + sigma * noise
            segments = jnp.diff(points[:, : 10 // STRIDE], axis=1, prepend=0)
            target = jnp.linalg.norm(segments, axis=2).sum(1)
            accel, curvature = commands(points, float(speed)).T
            bias = target - speed
            print(
                speed,
                sigma,
                float(bias.mean()),
                np.percentile(bias, 95),
                float((target < tracker.stop_speed).mean()),
                float(accel.mean()),
                float(abs(curvature).mean()),
            )

    c, a = CP3Config(increment_actions=False, sigma0=0.3), cp2_real_config()
    fixed = CP3Config()
    stopped = jax.vmap(lambda z: robust.waypoints(z, fixed))(fixed.sigma0 * noise)
    accel = commands(stopped, 0.0)[:, 0]
    print("default stopped mean accel, stop fraction", accel.mean(), (accel == 0).mean())
    params = robust.initialize(checkpoint, c)
    adversary = jax.tree.map(jnp.zeros_like, ppo.initialize(0))
    # The stock fixtures have no stationary queue. Keep this stress case separate.
    straight = make_scene("straight")

    def queue(tr):
        return tr.replace(x=tr.x.at[0].set(0).at[1].set(8), vel_x=tr.vel_x.at[:2].set(0))

    stopped_scene = straight.replace(
        log_trajectory=queue(straight.log_trajectory),
        sim_trajectory=queue(straight.sim_trajectory),
    )
    scenes = batch_scenes(*(make_scene(name) for name in SCENES), stopped_scene)

    def trial(scene, key, live, sigma, config):
        actor = dict(params, log_std=jnp.full_like(params["log_std"], jnp.log(sigma)))
        _, parts = robust.episode(actor, adversary, scene, live, key, config, a, model, tracker)
        return jnp.array(
            [parts[k].any() for k in ("collision_not_at_fault", "collision_at_fault", "offroad")]
        )

    run = jax.jit(jax.vmap(trial, (0, 0, None, None, None)), static_argnums=4)
    print("live sigma penalized_collision fault_collision offroad")
    for live in (False, True):
        for sigma in (0.001, 0.05, 0.1, 0.3, None):
            config = fixed if sigma is None else c
            events = [
                run(
                    scenes,
                    jax.random.split(jax.random.key(seed), len(SCENES) + 1),
                    live,
                    sigma or config.sigma0,
                    config,
                )
                for seed in range(16)
            ]
            rates = np.asarray(events)
            print(
                live,
                sigma or "default",
                rates[:, :-1].mean(axis=(0, 1)),
                "queue",
                rates[:, -1].mean(axis=0),
            )


def main():
    losses = json.loads((RUN / "checkpoints/cp3.losses.json").read_text())
    target = losses["target"]
    config = {k: v for k, v in target["configs"]["ego"].items() if not isinstance(v, dict)}
    config["horizon"] = target["configs"]["ego"]["data"]["horizon"]
    c = SimpleNamespace(**config)
    history = losses["history"]
    bc_path = ROOT / "cp1-run3/checkpoints/cp1.msgpack"
    path = ROOT / "cp2-run2/filtered/cp2_bank_filtered.npz"
    paths = dict(BC_CHECKPOINT=bc_path, CP3_BANK=path, bank_json=path.with_suffix(".json"))
    hashes = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in paths.items()}
    if any(target["input_sha256"][k] != v for k, v in hashes.items()):
        raise ValueError("Input hash mismatch")
    stats, slopes = windows(history, c)
    b = bank(path, c, len(history))
    comp = comparisons(stats, c)
    times = {
        k: int(v)
        for k, v in (
            line.split()
            for line in next((RUN / "logs").glob("times_cp3_*.tsv")).read_text().splitlines()
        )
    }
    rate = len(history) / losses["wall_seconds"]
    m = movement(c, bc_path, history[-1])
    powers = {n: power(n) for n in (30, 40, 50)}
    write_metrics_json(
        OUT / "diagnosis.json",
        dict(
            config=config,
            verified=hashes,
            iterations=len(history),
            advantages="masked batch z-score",
            windows=stats,
            slopes_per_1000=slopes,
            bank=b,
            comparison=comp,
            movement=m,
            power=powers,
            stages_seconds=times,
            fit_seconds=losses["wall_seconds"],
            iterations_per_second=rate,
        ),
    )
    first, last = stats["first200"], stats["last200"]
    print(f"{len(history)} iterations, {rate:.3f}/s. BC and both bank hashes verified.")
    for k in ("collision_not_at_fault", "collision_at_fault", "offroad_rate", "reward", "kl"):
        print(f"{k} (first/last 200): {first[k]:.4f} -> {last[k]:.4f}")
    print(
        f"Final KL {m['final_logged_kl']:.4f}, RMS {m['rms_coordinate_m']:.4f} m/axis, relative L2 {m['relative_l2']['total']:.3%}"
    )
    for key in ("synthetic", "synthetic_unmasked"):
        g = m[key]
        print(f"Synthetic n={g['n']} weighted KL/actor gradient norm ratio {g['ratio']:.3f}")
    print(f"Bank {b['total']} episodes, min/median/max {b['counts']}, <2s {b['under_2s']}/97")
    print(
        "Implied bank collision (deterministic priors invalid):",
        *[round(v[EVENT]["implied_bank"], 3) for v in comp["priors"].values()],
    )
    for mode, v in comp["modes"].items():
        print(
            f"{mode} n={v['n']} paired CI (pp) "
            + ", ".join(f"{100 * x:+.2f}" for x in v["paired"]["ci95"])
        )
    for n, p in powers.items():
        print(f"n={n} minimum saves McNemar/bootstrap {p['mcnemar']}/{p['bootstrap']}")
    print(
        f"TSV {sum(times.values())}s total: cache {times['5-cache']}, train {times['6-train']}, retrain {times['7-retrain']}, eval {times['8-eval']}, other {sum(list(times.values())[:5])}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exploration", action="store_true")
    if parser.parse_args().exploration:
        exploration()
    else:
        main()
