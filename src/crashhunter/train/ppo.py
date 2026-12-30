"""Episodic PPO for cached scenes and fixture checks. Step budgets count simulator frames."""

import math
from dataclasses import replace
from functools import partial

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState

from crashhunter.adversary import env, motion, rewards
from crashhunter.config import CP2AdversaryConfig
from crashhunter.fixtures.synthetic_scenes import batch_scenes, make_scene

DEFAULT_CONFIG = CP2AdversaryConfig()


class ActorCritic(nn.Module):
    """Gaussian controls and a separate value MLP."""

    @nn.compact
    def __call__(self, obs):
        x = obs / jnp.array(env.OBS_SCALE)
        h = nn.tanh(nn.Dense(32)(x))
        mean = nn.Dense(2, kernel_init=nn.initializers.zeros)(h)
        log_std = self.param("log_std", lambda key: jnp.log(jnp.array([0.65, 0.22]))).clip(-3, 1)
        v = nn.tanh(nn.Dense(32)(x))
        return mean, log_std, nn.Dense(1)(v)[..., 0]


model = ActorCritic()


def controls(z, speed):
    """Clip Gaussian commands to unit range. Steering requests a fraction
    of lateral acceleration, converted to curvature at each frame's speed.
    """
    a, lateral = z.clip(-1, 1)
    return jnp.array(
        [
            a * jnp.where(a < 0, motion.MAX_BRAKING, motion.MAX_ACCEL),
            lateral * motion.MAX_LATERAL / jnp.maximum(1.0, speed) ** 2,
        ]
    )


def log_prob(z, mean, ls):
    return (-0.5 * ((z - mean) * jnp.exp(-ls)) ** 2 - ls - 0.5 * math.log(2 * math.pi)).sum(-1)


def episode(
    params, scene, key, c, length, replay=False, deterministic=False, planner=None, trace=False
):
    s, o = env.reset(scene, c)

    started_behind = o[0] > 0

    def decision(carry, k):
        s, o, done = carry
        initial_speed = o[6]
        if not replay:
            mean, ls, value = model.apply(params, o)
            z = mean if deterministic else mean + jnp.exp(ls) * jax.random.normal(k, (2,))

        def frame(carry, _):
            s, o, done = carry
            action = None if replay else controls(z, o[6])
            ns, no, r, d, info = env.step(s, action, c, replay=replay, planner=planner)
            realism = (
                info["adversary_at_fault"]
                | info["kinematic_infeasible"]
                | info["adversary_offroad"]
                | (info["log_drift"] > 0)
            )
            # Rotate the relative position back to ego axes for the fixture diagnostic.
            ahead = -(no[3] * no[0] + no[2] * no[1])
            lateral = no[2] * no[0] - no[3] * no[1]
            cut_in = (
                started_behind
                & info["ego_collision"]
                & (ahead > 0)
                & (jnp.abs(lateral) < 1.8)
                & (no[6] < initial_speed)
            )
            events = jnp.array([info["ego_collision"], info["adversary_at_fault"], realism, cut_in])
            # Ignore padding after a terminal event, including partial action repeats.
            next_state = jax.tree.map(lambda old, new: jnp.where(done, old, new), (s, o), (ns, no))
            detail = None
            if trace:
                detail = dict(
                    **info,
                    path_deviation=rewards.path_deviation(ns.scene, ns.index),
                    active=~done,
                    actions=None if replay else env.clip_action(action, o[6]),
                )
            return (*next_state, done | d), (jnp.where(done, 0.0, r), events & ~done, detail)

        nxt, (r, events, detail) = jax.lax.scan(frame, carry, None, length=c.decision_interval)
        if replay:
            return nxt, (None, events.any(0), detail)
        sample = dict(
            obs=o,
            z=z,
            logp=log_prob(z, mean, ls),
            value=value,
            reward=r.sum(),
            done=nxt[2],
            mask=~done,
        )
        return nxt, (sample, events.any(0), detail)

    (final, _, _), (data, events, detail) = jax.lax.scan(
        decision,
        (s, o, jnp.array(False)),
        jax.random.split(key, math.ceil(length / c.decision_interval)),
    )
    if trace:
        return final, jax.tree.map(lambda x: x.reshape((-1, *x.shape[2:]))[:length], detail)
    return data, events.any(0)


def advantages(data, c):
    def backward(carry, x):
        adv, v = carry
        discount = c.gamma * (~x["done"])
        delta = x["reward"] + discount * v - x["value"]
        a = delta + discount * c.gae_lambda * adv
        return (a, x["value"]), a

    zeros = jnp.zeros_like(data["value"][0])
    _, adv = jax.lax.scan(backward, (zeros, zeros), data, reverse=True)
    mask = data["mask"]
    norm = (adv - jnp.mean(adv, where=mask)) / (jnp.std(adv, where=mask) + 1e-6)
    return dict(**data, adv=norm, returns=adv + data["value"])


def loss(params, b, c):
    mean, ls, v = model.apply(params, b["obs"])
    ratio = jnp.exp(log_prob(b["z"], mean, ls) - b["logp"])
    policy = jnp.minimum(ratio * b["adv"], ratio.clip(1 - c.clip, 1 + c.clip) * b["adv"])
    entropy = (ls + 0.5 * math.log(2 * math.pi * math.e)).sum()
    objective = 0.5 * (v - b["returns"]) ** 2 - policy - c.entropy_coef * entropy
    return jnp.where(b["mask"], objective, 0).sum() / jnp.maximum(1, b["mask"].sum())


def optimizer(params, c):
    return TrainState.create(
        apply_fn=model.apply,
        params=params,
        tx=optax.chain(optax.clip_by_global_norm(1.0), optax.adam(c.lr)),
    )


@partial(jax.jit, static_argnames=("c", "planner"))
def iteration(state, scenes, roll, learn, c, planner=None):
    data, events = jax.vmap(
        lambda s, k: episode(state.params, s, k, c, c.rollout_length, planner=planner),
        out_axes=(1, 0),
    )(scenes, jax.random.split(roll, c.num_envs))
    batch = jax.tree.map(lambda x: x.reshape((-1, *x.shape[2:])), advantages(data, c))
    n = batch["mask"].size

    def minibatch(state, idx):
        b = jax.tree.map(lambda x: x[idx], batch)
        objective, g = jax.value_and_grad(loss)(state.params, b, c)
        return state.apply_gradients(grads=g), objective

    def epoch(state, k):
        idx = jax.random.permutation(k, n).reshape(math.gcd(n, c.minibatches), -1)
        return jax.lax.scan(minibatch, state, idx)

    state, losses = jax.lax.scan(epoch, state, jax.random.split(learn, c.epochs))
    return state, dict(
        loss=losses.mean(),
        reward=data["reward"].sum(0).mean(),
        collision=events[:, 0].mean(),
        fault=events[:, 1].mean(),
        realism_penalty=events[:, 2].mean(),
    )


@partial(jax.jit, static_argnames=("c", "planner"))
def optimize(params, pool, key, c, planner=None):
    state = optimizer(params, c)

    def update(state, key):
        sample, roll, learn = jax.random.split(key, 3)
        ids = jax.random.permutation(sample, pool.shape[0])[: c.num_envs]
        scenes = jax.tree.map(lambda x: x[ids], pool)
        return iteration(state, scenes, roll, learn, c, planner)

    iterations = math.ceil(c.total_steps / (c.num_envs * c.rollout_length))
    state, history = jax.lax.scan(update, state, jax.random.split(key, iterations))
    return state.params, history


def initialize(seed):
    """Return the exact initial policy used for this training seed."""
    init, _ = jax.random.split(jax.random.key(seed))
    return model.init(init, jnp.zeros(len(env.OBS_SCALE)))


def train(config, scene_name, seed, planner=None):
    """Train on a resampled fixture pool. Each rollout starts fresh.

    Gamma and GAE lambda apply per policy decision. Batches include terminal
    padding for static shapes, excluded from both rewards and optimization.
    """
    length = min(config.horizon or config.rollout_length, config.rollout_length)
    c = replace(config, horizon=length, rollout_length=length)
    pool = batch_scenes(
        *(
            make_scene(scene_name, seed=seed * 10000 + i, jitter=c.jitter)
            for i in range(2 * c.num_envs)
        )
    )
    _, key = jax.random.split(jax.random.key(seed))
    return optimize(initialize(seed), pool, key, c, planner)


@partial(jax.jit, static_argnames=("deterministic", "replay", "config", "planner"))
def _evaluate(params, scenes, deterministic, replay, config, key, planner):
    length = config.horizon or scenes.log_trajectory.num_timesteps - 1
    events = jax.vmap(
        lambda s, k: episode(params, s, k, config, length, replay, deterministic, planner)[1]
    )(scenes, jax.random.split(key, scenes.shape[0]))
    return dict(
        ego_collision=events[:, 0],
        adversary_at_fault=events[:, 1],
        realism_penalty=events[:, 2],
        cut_in=events[:, 3],
    )


def evaluate(params, scenes, deterministic=True, *, config=DEFAULT_CONFIG, seed=0, planner=None):
    """Return boolean arrays, one entry per scene in a Waymax batch."""
    replay = isinstance(params, str)
    if replay:
        if params != "replay":
            raise ValueError("Expected parameters or replay")
        params = None
    return _evaluate(params, scenes, deterministic, replay, config, jax.random.key(seed), planner)
