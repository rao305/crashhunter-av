"""Behavior cloning with an on-disk cache and normalized bicycle controls."""

import json
from pathlib import Path

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization
from flax.training.train_state import TrainState
from waymax import datatypes

from crashhunter.data.womd import batches
from crashhunter.features import SCALE, WIDTH, extract, features


class Policy(nn.Module):
    sizes: tuple[int, ...]

    @nn.compact
    def __call__(self, x):
        for size in self.sizes:
            x = nn.gelu(nn.LayerNorm()(nn.Dense(size)(x)))
        return nn.Dense(2, kernel_init=nn.initializers.normal(0.001))(x)


def initialize(cfg, steps, lr=None):
    model = Policy(cfg.hidden_sizes)
    params = model.init(jax.random.key(cfg.seed), jnp.zeros(WIDTH))["params"]
    schedule = optax.cosine_decay_schedule(cfg.learning_rates[0] if lr is None else lr, steps)
    return TrainState.create(apply_fn=model.apply, params=params, tx=optax.adamw(schedule))


@jax.jit
def train_step(state, x, y):
    def loss(params):
        pred = state.apply_fn({"params": params}, x)
        return jnp.mean((pred - y) ** 2)

    value, grad = jax.value_and_grad(loss)(state.params)
    return state.apply_gradients(grads=grad), value


def save(path, params):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(serialization.to_bytes(dict(params=params, scale=SCALE)))


def load(path):
    return serialization.msgpack_restore(Path(path).read_bytes())


def planner(checkpoint):
    params = checkpoint["params"]
    model = Policy(
        tuple(
            params[f"Dense_{i}"]["bias"].size
            for i in range(sum(k.startswith("Dense_") for k in params) - 1)
        )
    )

    def act(state):
        command = model.apply({"params": params}, features(state)) * checkpoint["scale"]
        mask = state.object_metadata.is_sdc[:, None]
        return datatypes.Action(data=jnp.where(mask, command, 0), valid=mask)

    return act


def build_cache(iterator, directory, cfg):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    index = directory / "count"
    index.unlink(missing_ok=True)
    count = 0
    for _, states in batches(iterator, cfg.scene_batch):
        x, y, ok = jax.device_get(extract(states, cfg.data.horizon))
        rows = np.concatenate((x[ok], y[ok]), axis=-1).astype(np.float16)
        if not np.isfinite(rows).all():
            raise ValueError("Non-finite training data")
        np.save(directory / f"{count}.npy", rows)
        count += 1
    index.write_text(str(count))


@jax.jit
def validation_loss(state, x, y):
    pred = state.apply_fn({"params": state.params}, x)
    return jnp.mean((pred - y) ** 2)


def train(directory, checkpoint, cfg):
    directory = Path(directory)
    count = int((directory / "count").read_text())
    if count < 2:
        raise ValueError("Need at least two cached scenario batches for validation")
    rng = np.random.default_rng(cfg.seed)
    indices = rng.permutation(count)
    held_out = (count + 19) // 20

    def read(part):
        rows = np.concatenate([np.load(directory / f"{i}.npy") for i in part])
        if not len(rows):
            raise ValueError("Empty cache split")
        return rows

    val = read(indices[:held_out])
    data = read(indices[held_out:])
    best = float("inf")
    report = dict(runs=[])
    for lr in cfg.learning_rates:
        print(f"Learning rate {lr}", flush=True)
        history = []
        report["runs"].append(dict(lr=lr, epochs=history))
        for record, params in _epochs(data, val, cfg, lr):
            history.append(record)
            if record["val_mse"] < best:
                save(checkpoint, params)
                best = record["val_mse"]
                report["selected"] = dict(lr=lr, **record)
            Path(checkpoint).with_suffix(".losses.json").write_text(
                json.dumps(report, indent=2) + "\n"
            )


def _epochs(data, val, cfg, lr):
    rng = np.random.default_rng(cfg.seed)
    size = cfg.batch_size
    state = initialize(cfg, cfg.bc_epochs * ((len(data) + size - 1) // size), lr)
    for epoch in range(cfg.bc_epochs):
        order = rng.permutation(len(data))
        train_sum = val_sum = 0.0
        for start in range(0, len(data), size):
            batch = data[order[start : start + size]].astype(np.float32)
            state, loss = train_step(state, batch[:, :-2], batch[:, -2:])
            train_sum += loss * len(batch)
        for start in range(0, len(val), size):
            batch = val[start : start + size].astype(np.float32)
            val_sum += validation_loss(state, batch[:, :-2], batch[:, -2:]) * len(batch)
        train_mse = float(train_sum) / len(data)
        val_mse = float(val_sum) / len(val)
        if not np.isfinite([train_mse, val_mse]).all():
            raise ValueError("Non-finite BC loss")
        print(f"Epoch {epoch + 1} train MSE {train_mse:.6g} val MSE {val_mse:.6g}", flush=True)
        yield dict(epoch=epoch + 1, train_mse=train_mse, val_mse=val_mse), state.params
