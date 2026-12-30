"""On-policy waypoint PPO. Each batch contains complete, terminal-masked episodes."""

import json
import math
import time
from functools import partial

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from crashhunter.adversary import cache, env, motion, rewards
from crashhunter.eval import runner
from crashhunter.eval.metrics import route_progress
from crashhunter.features import WAYPOINTS, WIDTH, features
from crashhunter.planners import bc, tracking
from crashhunter.train import ppo

VALUE = nn.Sequential([nn.Dense(128), nn.tanh, nn.Dense(64), nn.tanh, nn.Dense(1)])


def initialize(checkpoint, c):
    if not -4 <= math.log(c.sigma0) <= 1:
        raise ValueError("Initial log sigma outside [-4,1]")
    return dict(
        mean=checkpoint["params"],
        log_std=jnp.full(2 * WAYPOINTS, jnp.log(c.sigma0)),
        value=VALUE.init(jax.random.key(c.seed), jnp.zeros(WIDTH)),
    )


def policy(params, spec):
    return dict(params=params["mean"], spec=spec)


def save(path, params, spec):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(serialization.to_bytes(dict(params=params, spec=json.dumps(spec))))


def load(path):
    raw = serialization.msgpack_restore(path.read_bytes())
    return policy(raw["params"], json.loads(raw["spec"]))


def kl(mean, ls, reference, sigma):
    delta = ls - jnp.log(sigma)
    return 0.5 * (jnp.expm1(2 * delta) - 2 * delta + ((mean - reference) / sigma) ** 2).sum(-1)


def mix(rng, c, n, bank_size):
    if not 0 <= c.adv_fraction <= 1 or not 0 <= c.bank_fraction <= 1:
        raise ValueError("Invalid sampling fraction")
    adv = round(c.num_envs * c.adv_fraction)
    bank = round(adv * c.bank_fraction)
    counts = dict(normal=c.num_envs - adv, live=adv - bank, bank=bank)
    ids = np.concatenate(
        (rng.integers(n, size=c.num_envs - bank), n + rng.integers(bank_size, size=bank))
    )
    live = np.repeat([False, True, getattr(c, "bank_live", False)], list(counts.values()))
    return ids, live, counts


def bank_scene(scene, i, track):
    """Replace only the selected car's replay reference. Hold its final pose at rest."""
    log = scene.log_trajectory
    start = int(scene.timestep)
    valid = track["adversary_valid"]
    length = int(valid.sum())
    if not length or not valid[:length].all() or length > log.num_timesteps - start:
        raise ValueError("Invalid bank track")
    updates = {}
    for field in ("x", "y", "yaw", "vel_x", "vel_y"):
        array = getattr(log, field).copy()
        values = track["adversary_" + field][:length]
        array[i, start : start + length] = values
        array[i, start + length :] = 0 if field.startswith("vel") else values[-1]
        updates[field] = array
    return scene.replace(log_trajectory=log.replace(**updates))


def terms(scene, start, previous, info, c):
    ego = jnp.argmax(scene.object_metadata.is_sdc)
    tr = scene.sim_trajectory
    ix = scene.timestep + jnp.arange(-2, 1)
    signals = motion.signals(tr.speed[ego, ix], tr.yaw[ego, ix], tr.valid[ego, ix], c)
    progress = route_progress(scene, start)[0]
    at_fault = info["ego_collision"] & info["adversary_at_fault"]
    return progress, dict(
        progress=c.progress_weight * (progress - previous),
        collision_not_at_fault=info["ego_collision"] & ~at_fault,
        collision_at_fault=at_fault,
        offroad=-c.offroad_cost * info["ego_offroad"],
        jerk=-c.jerk_cost * jax.nn.relu(jnp.nan_to_num(signals["jerk"][-1]) - c.jerk_limit),
        lateral=-c.lateral_cost
        * jax.nn.relu(jnp.nan_to_num(signals["lateral_accel"][-1]) - c.lateral_limit),
        deviation=-c.deviation_cost * rewards.log_drift(scene, ego, c.deviation_limit),
    )


def action_mean(points, c):
    """Gaussian coordinates shared by rollout, PPO and the frozen BC reference."""
    if c.increment_actions:
        points = jnp.diff(points, axis=-2, prepend=0)
    return points.reshape((*points.shape[:-2], -1))


def waypoints(z, c):
    points = z.reshape(WAYPOINTS, 2)
    return jnp.cumsum(points, axis=0) if c.increment_actions else points


def episode(params, adversary, scene, live, key, c, a, model, tracker):
    state, obs = env.reset(scene, a)

    def step(carry, k):
        state, obs, held, previous, done = carry
        x = features(state.scene)
        mean = action_mean(model.apply({"params": params["mean"]}, x), c)
        ls = params["log_std"]
        z = mean + jnp.exp(ls) * jax.random.normal(k, mean.shape)

        def planner(scene):
            return tracking.action(scene, waypoints(z, c), tracker)

        held = jnp.where(
            (state.scene.timestep - state.start) % a.decision_interval == 0,
            ppo.model.apply(adversary, obs)[0],
            held,
        )
        nxt, no, _, terminal, info = env.step(
            state, ppo.controls(held, obs[6]), a, planner=planner, live=live
        )
        progress, parts = terms(nxt.scene, state.start, previous, info, c)
        parts = jax.tree.map(lambda v: jnp.where(done, 0.0, v), parts)
        reward = (
            parts["progress"]
            + parts["offroad"]
            + parts["jerk"]
            + parts["lateral"]
            + parts["deviation"]
            - c.collision_cost * parts["collision_not_at_fault"]
        )
        data = dict(
            obs=x,
            z=z,
            logp=ppo.log_prob(z, mean, ls),
            value=VALUE.apply(params["value"], x)[0],
            reward=reward,
            mask=~done,
            done=done | terminal,
        )
        return (nxt, no, held, progress, done | terminal), (data, parts)

    initial = (state, obs, jnp.zeros(2), route_progress(scene, state.start)[0], jnp.array(False))
    return jax.lax.scan(step, initial, jax.random.split(key, c.data.horizon))[1]


@partial(jax.jit, static_argnames=("c", "a", "model", "tracker"))
def iteration(state, reference, adversary, scenes, live, sources, key, c, a, model, tracker):
    roll, learn = jax.random.split(key)
    data, parts = jax.vmap(
        lambda s, flag, k: episode(state.params, adversary, s, flag, k, c, a, model, tracker),
        out_axes=1,
    )(scenes, live, jax.random.split(roll, c.num_envs))
    batch = jax.tree.map(lambda x: x.reshape((-1, *x.shape[2:])), ppo.advantages(data, c))
    n = batch["mask"].size
    batch["reference"] = action_mean(model.apply({"params": reference}, batch["obs"]), c)

    def loss(params, b):
        mean = action_mean(model.apply({"params": params["mean"]}, b["obs"]), c)
        ls = params["log_std"]
        ratio = jnp.exp(ppo.log_prob(b["z"], mean, ls) - b["logp"])

        def avg(x):
            return jnp.where(b["mask"], x, 0).sum() / jnp.maximum(b["mask"].sum(), 1)

        actor = -avg(jnp.minimum(ratio * b["adv"], ratio.clip(1 - c.clip, 1 + c.clip) * b["adv"]))
        critic = 0.5 * avg((VALUE.apply(params["value"], b["obs"])[:, 0] - b["returns"]) ** 2)
        penalty = avg(kl(mean, ls, b["reference"], c.sigma0))
        total = actor + critic + c.kl_coef * penalty
        return total, dict(
            loss=total,
            actor=actor,
            critic=critic,
            kl=penalty,
            entropy=(ls + 0.5 * math.log(2 * math.pi * math.e)).sum(),
        )

    def update(state, idx):
        b = jax.tree.map(lambda x: x[idx], batch)
        (_, stats), grad = jax.value_and_grad(loss, has_aux=True)(state.params, b)
        state = state.apply_gradients(grads=grad)
        return state.replace(
            params=dict(state.params, log_std=state.params["log_std"].clip(-4, 1))
        ), stats

    def epoch(state, k):
        return jax.lax.scan(
            update, state, jax.random.permutation(k, n).reshape(math.gcd(c.minibatches, n), -1)
        )

    state, stats = jax.lax.scan(epoch, state, jax.random.split(learn, c.epochs))
    by_source = {}
    for i, name in enumerate(("normal", "live", "bank")):
        mask = sources == i
        by_source[name] = {
            k: jnp.where(mask, parts[k].sum(0), 0).sum() / jnp.maximum(mask.sum(), 1)
            for k in ("collision_not_at_fault", "collision_at_fault", "offroad", "progress")
        }
    return state, dict(
        by_source=by_source,
        **jax.tree.map(jnp.mean, stats),
        reward=data["reward"].sum(0).mean(),
        **jax.tree.map(lambda x: x.sum(0).mean(), parts),
    )


def fit(pool, bank, checkpoint, adversary, c, a, max_iterations=100000, *, snapshots=None):
    start = time.monotonic()
    spec = checkpoint["spec"]
    model = bc.Policy(tuple(spec["hidden_sizes"]))
    tracker = tracking.Tracker(**spec["tracker"])
    state = ppo.optimizer(initialize(checkpoint, c), c)
    key = jax.random.key(c.seed)
    rng = np.random.default_rng(c.seed)
    history = []
    next_snapshot = c.select_every
    n = pool.shape[0]
    for i in range(max_iterations):
        if i and time.monotonic() - start >= c.train_seconds:
            break
        ids, live, counts = mix(rng, c, n, bank.shape[0])
        scenes = jax.tree.map(
            lambda x, y: np.concatenate((x, y)),
            cache.batch(pool, ids[ids < n]),
            cache.batch(bank, ids[ids >= n] - n),
        )
        key, k = jax.random.split(key)
        sources = np.repeat(np.arange(3), list(counts.values()))
        state, stats = iteration(
            state, checkpoint["params"], adversary, scenes, live, sources, k, c, a, model, tracker
        )
        row = dict(
            iteration=i + 1,
            sources=counts,
            **jax.tree.map(float, stats),
            seconds=time.monotonic() - start,
        )
        print(json.dumps(row, allow_nan=False), flush=True)
        history.append(row)
        if snapshots is not None and c.select_every and row["seconds"] >= next_snapshot:
            snapshots.append((row["seconds"], i + 1, jax.device_get(state.params)))
            next_snapshot = (int(row["seconds"] / c.select_every) + 1) * c.select_every
    if (
        snapshots is not None
        and c.select_every
        and (not snapshots or snapshots[-1][1] != len(history))
    ):
        snapshots.append((history[-1]["seconds"], len(history), jax.device_get(state.params)))
    return state.params, dict(history=history, wall_seconds=time.monotonic() - start)


def best_snapshot(rows, reference):
    eligible = [
        i
        for i, r in enumerate(rows)
        if r["collision"] <= reference["collision"] + 0.01
        and r["offroad"] <= reference["offroad"] + 0.01
        and r["progress"] >= reference["progress"] - 0.015
    ]
    if not eligible:
        return max(range(len(rows)), key=lambda i: rows[i]["progress"])
    return min(
        eligible, key=lambda i: (rows[i]["attacked_not_at_fault_collision"], -rows[i]["progress"])
    )


def select(pool, snapshots, checkpoint, frozen, c, a):
    """Score mean policies on disjoint training subsets, compiling once per mode."""
    start = time.monotonic()
    ids = np.random.default_rng(c.seed).permutation(pool.shape[0])
    if len(ids) < 2:
        raise ValueError("Selection needs at least two training scenes")
    n = min(512, len(ids) - 1)
    normal, attacked = ids[:n], ids[n : n + 256]

    def score(scene, mean, adversary):
        planner = bc.planner(dict(params=mean, spec=checkpoint["spec"]))
        row = runner.simulate(scene, adversary, planner, a)
        if adversary is None:
            return {k: row[k] for k in ("collision", "offroad", "progress")}
        return dict(attacked_not_at_fault_collision=row["collided"] & ~row["at_fault"])

    run = jax.jit(jax.vmap(score, in_axes=(0, None, None)))

    def metrics(mean, subset, params):
        chunks = []
        for offset in range(0, len(subset), a.num_envs):
            part = subset[offset : offset + a.num_envs]
            batch = cache.batch(pool, np.pad(part, (0, a.num_envs - len(part)), mode="edge"))
            data = jax.device_get(run(batch, mean, params))
            chunks.append({k: v[: len(part)] for k, v in data.items()})
        return jax.tree.map(
            lambda *values: float(np.mean(np.concatenate(values), dtype=float)), *chunks
        )

    reference = metrics(checkpoint["params"], normal, None)
    rows = [
        dict(
            seconds=seconds,
            iteration=i,
            **metrics(p["mean"], normal, None),
            **metrics(p["mean"], attacked, frozen),
        )
        for seconds, i, p in snapshots
    ]
    chosen = best_snapshot(rows, reference)
    return snapshots[chosen][2], dict(
        bc=reference,
        snapshots=rows,
        selected_iteration=rows[chosen]["iteration"],
        normal_n=len(normal),
        attacked_n=len(attacked),
        wall_seconds=time.monotonic() - start,
    )
