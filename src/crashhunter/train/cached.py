"""Wall-clock PPO with uniform scene sampling and a fixed train-only holdout."""

import json
import time
from dataclasses import replace

import jax
import numpy as np

from crashhunter.adversary.cache import batch
from crashhunter.train import ppo


def fit(pool, indices, c, planner, seconds, max_iterations, *, initial=None):
    if seconds <= 0 or max_iterations < 1 or not len(indices):
        raise ValueError("Need positive budget and nonempty train split")
    start = time.monotonic()
    state = ppo.optimizer(ppo.initialize(0) if initial is None else initial, c)
    rng = np.random.default_rng(0)
    key = jax.random.key(0)
    history = []
    for i in range(max_iterations):
        if i and time.monotonic() - start >= seconds:
            break
        ids = rng.choice(indices, c.num_envs, replace=len(indices) < c.num_envs)
        key, roll, learn = jax.random.split(key, 3)
        state, metrics = ppo.iteration(state, batch(pool, ids), roll, learn, c, planner)
        row = {k: float(v) for k, v in metrics.items()}
        row.update(iteration=i + 1, seconds=time.monotonic() - start, lr=c.lr)
        print(json.dumps(row, allow_nan=False), flush=True)
        history.append(row)
    jax.block_until_ready(state.params)
    elapsed = time.monotonic() - start
    return state.params, dict(
        budget_seconds=seconds,
        max_iterations=max_iterations,
        wall_seconds=elapsed,
        iterations=len(history),
        padded_steps_per_second=len(history) * c.num_envs * c.horizon / elapsed,
        history=history,
    )


def tune(pool, c, planner, seconds, max_iterations):
    order = np.random.default_rng(0).permutation(pool.shape[0])
    n = (len(order) + 19) // 20
    held = order[:n]
    runs = []
    for lr in (3e-4, 1e-4):
        cfg = replace(c, lr=lr)
        params, stats = fit(pool, order[n:], cfg, planner, seconds, max_iterations)
        counts = np.zeros(2)
        for start in range(0, n, c.num_envs):
            events = ppo.evaluate(
                params, batch(pool, held[start : start + c.num_envs]), config=cfg, planner=planner
            )
            counts += [int(events[k].sum()) for k in ("ego_collision", "realism_penalty")]
        collision, penalty = counts / n
        runs.append(
            dict(
                lr=lr,
                collision_rate=collision,
                realism_penalty_rate=penalty,
                score=collision - penalty,
                **stats,
            )
        )
    return dict(
        seed=0,
        held_out_indices=held.tolist(),
        runs=runs,
        selected_lr=max(runs, key=lambda r: r["score"])["lr"],
    )
