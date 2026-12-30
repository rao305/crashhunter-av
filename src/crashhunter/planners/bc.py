"""Behavior cloning with an on-disk cache and ego-frame waypoint targets."""

import json
from dataclasses import asdict
from pathlib import Path

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization
from flax.training.train_state import TrainState

from crashhunter.data.womd import batches
from crashhunter.features import FEATURE_VERSION, STRIDE, WAYPOINTS, WIDTH, extract, features
from crashhunter.planners.tracking import Tracker, action


class Policy(nn.Module):
    sizes: tuple[int, ...]

    @nn.compact
    def __call__(self, x):
        for size in self.sizes:
            x = nn.gelu(nn.LayerNorm()(nn.Dense(size)(x)))
        return nn.Dense(2 * WAYPOINTS, kernel_init=nn.initializers.normal(0.001))(x).reshape(
            (*x.shape[:-1], WAYPOINTS, 2)
        )


def initialize(cfg, steps, lr=None):
    model = Policy(cfg.hidden_sizes)
    params = model.init(jax.random.key(cfg.seed), jnp.zeros(WIDTH))["params"]
    schedule = optax.cosine_decay_schedule(cfg.learning_rates[0] if lr is None else lr, steps)
    return TrainState.create(apply_fn=model.apply, params=params, tx=optax.adamw(schedule))


def unpack(batch):
    x = batch[:, :WIDTH]
    y = batch[:, WIDTH : WIDTH + 2 * WAYPOINTS].reshape((-1, WAYPOINTS, 2))
    return x, y, batch[:, -WAYPOINTS - 1 : -1], batch[:, -1]


@jax.jit
def train_step(state, batch):
    x, y, mask, weight = unpack(batch)

    def loss(params):
        pred = state.apply_fn({"params": params}, x)
        errors = optax.huber_loss(pred, y).mean(-1)
        return jnp.mean(weight * (errors * mask).sum(-1) / mask.sum(-1))

    value, grad = jax.value_and_grad(loss)(state.params)
    return state.apply_gradients(grads=grad), value


def save(path, params, cfg, tracker=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    spec = dict(
        hidden_sizes=cfg.hidden_sizes,
        feature_version=FEATURE_VERSION,
        width=WIDTH,
        waypoints=WAYPOINTS,
        stride_steps=STRIDE,
        dt_s=0.1,
        frame="ego_xy_m",
        tracker=asdict(tracker or Tracker()),
    )
    path.write_bytes(serialization.to_bytes(dict(params=params, spec=json.dumps(spec))))


def load(path):
    checkpoint = serialization.msgpack_restore(Path(path).read_bytes())
    if "spec" not in checkpoint:
        raise ValueError("Rebuild legacy BC checkpoint")
    spec = checkpoint["spec"] = json.loads(checkpoint["spec"])
    if (
        spec["feature_version"],
        spec["width"],
        spec["waypoints"],
        spec["stride_steps"],
        spec["dt_s"],
        spec["frame"],
    ) != (FEATURE_VERSION, WIDTH, WAYPOINTS, STRIDE, 0.1, "ego_xy_m"):
        raise ValueError("Unsupported BC specification")
    return checkpoint


def predictor(checkpoint):
    model = Policy(tuple(checkpoint["spec"]["hidden_sizes"]))
    return lambda x: model.apply({"params": checkpoint["params"]}, x)


def planner(checkpoint):
    predict = predictor(checkpoint)
    tracker = Tracker(**checkpoint["spec"]["tracker"])
    return lambda state: action(state, predict(features(state)), tracker)


def build_cache(iterator, directory, cfg):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    index = directory / "count"
    index.unlink(missing_ok=True)
    rng = np.random.default_rng(cfg.seed)
    if not 0 <= cfg.dart_fraction <= 0.5:
        raise ValueError("Invalid DART fraction")
    count = 0
    for ids, states in batches(iterator, cfg.scene_batch):
        shape = (len(ids), cfg.data.horizon)
        for noisy in (False, True):
            noise = None
            if noisy:
                if not cfg.dart_fraction:
                    break
                noise = np.stack(
                    [
                        rng.normal(0, cfg.sigma_lat, shape),
                        rng.normal(0, cfg.sigma_yaw, shape),
                        rng.uniform(-cfg.speed_noise, cfg.speed_noise, shape),
                    ],
                    axis=-1,
                ).astype(np.float32)
            x, y, mask, w = jax.device_get(extract(states, cfg.data.horizon, noise))
            keep = mask.any(-1)
            if noisy:
                # Fraction of the combined cache, up to one added copy per clean row.
                keep &= rng.random(shape) < cfg.dart_fraction / (1 - cfg.dart_fraction)
            rows = np.concatenate(
                (x[keep], y[keep].reshape(-1, 2 * WAYPOINTS), mask[keep], w[keep, None]), axis=-1
            ).astype(np.float16)
            if not np.isfinite(rows).all():
                raise ValueError("Non-finite training data")
            suffix = "-dart" if noisy else ""
            np.save(directory / f"{count}{suffix}.npy", rows)
        count += 1
    index.write_text(str(count))


@jax.jit
def validation_loss(state, batch):
    x, y, mask, _ = unpack(batch)
    pred = state.apply_fn({"params": state.params}, x)
    return jnp.mean((jnp.linalg.norm(pred - y, axis=-1) * mask).sum(-1) / mask.sum(-1))


def train(directory, checkpoint, cfg):
    directory = Path(directory)
    count = int((directory / "count").read_text())
    if count < 2:
        raise ValueError("Need at least two cached scenario batches for validation")
    rng = np.random.default_rng(cfg.seed)
    indices = rng.permutation(count)
    held_out = (count + 19) // 20

    def read(part, suffixes=("",)):
        rows = np.concatenate(
            [np.load(directory / f"{i}{suffix}.npy") for i in part for suffix in suffixes]
        )
        if not len(rows):
            raise ValueError("Empty cache split")
        return rows

    val = read(indices[:held_out])
    data = read(indices[held_out:], ("", "-dart") if cfg.dart_fraction else ("",))
    best = float("inf")
    report = dict(runs=[])
    for lr in cfg.learning_rates:
        print(f"Learning rate {lr}", flush=True)
        history = []
        report["runs"].append(dict(lr=lr, epochs=history))
        for record, params in _epochs(data, val, cfg, lr):
            history.append(record)
            if record["val_ade"] < best:
                save(checkpoint, params, cfg)
                best = record["val_ade"]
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
            state, loss = train_step(state, batch)
            train_sum += loss * len(batch)
        for start in range(0, len(val), size):
            batch = val[start : start + size].astype(np.float32)
            val_sum += validation_loss(state, batch) * len(batch)
        train_huber = float(train_sum) / len(data)
        val_ade = float(val_sum) / len(val)
        if not np.isfinite([train_huber, val_ade]).all():
            raise ValueError("Non-finite BC loss")
        print(f"Epoch {epoch + 1} train Huber {train_huber:.6g} val ADE {val_ade:.6g}", flush=True)
        yield dict(epoch=epoch + 1, train_huber=train_huber, val_ade=val_ade), state.params
