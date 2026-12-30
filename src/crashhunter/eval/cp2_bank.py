"""Offline CP2 diagnostics. No logs or vehicle dimensions in v1 banks."""

import io
import json
import tarfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from crashhunter.adversary import motion
from crashhunter.config import CP2AdversaryConfig
from crashhunter.eval.metrics import write_metrics_json


def read_bank(source):
    path = Path(source)
    if path.is_dir():
        if (path / "mining").is_dir():
            path = path / "mining"
        path = path / "cp2_bank.npz"
    if path.suffix == ".npz":
        index = json.loads(path.with_suffix(".json").read_text())
        data = path
    else:
        with tarfile.open(path) as tar:
            index = json.load(tar.extractfile("mining/cp2_bank.json"))
            data = io.BytesIO(tar.extractfile("mining/cp2_bank.npz").read())
    with np.load(data) as z:
        arrays = dict(z)
    if arrays["scenario_id"].tolist() != [r["scenario_id"] for r in index["entries"]]:
        raise ValueError("Bank order mismatch")
    return index, arrays


DEFAULT_CONFIG = CP2AdversaryConfig()


def classify(arrays, c=DEFAULT_CONFIG):
    """Approximate pair contact within 6 x 3.2 m center offsets (allow
    angled/oversize vehicles), or accept overlap proved by the original flag.
    """

    def one(row):
        def vector(prefix, field=""):
            return jnp.stack([row[prefix + "_" + field + k] for k in "xy"], axis=-1)

        delta = vector("adversary") - vector("ego")
        ev, av = vector("ego", "vel_"), vector("adversary", "vel_")
        yaw = row["ego_yaw"]
        valid = row["adversary_valid"]
        t = row["first_collision_step"] - 10
        x, y = motion.local(delta[t], yaw[t])
        pair = row["at_fault"] | ((abs(x) <= 6) & (abs(y) <= 3.2))
        fault = pair & motion.track_fault(delta, yaw, ev, av, valid & row["ego_valid"], t, 0)
        speed = jnp.linalg.norm(av, axis=-1)

        def step(k, action):
            ids = k + jnp.arange(-c.persistence_steps - 1, 1)
            i = jnp.maximum(ids, 0)
            return motion.infeasible(
                speed[i], row["adversary_yaw"][i], valid[i] & (ids >= 0), c, action
            )

        times = jnp.arange(1, valid.size)
        bad = jax.vmap(step)(times, row["actions"])
        return fault, (bad & (times <= t)).any()

    return jax.device_get(
        jax.jit(jax.vmap(one))({k: v for k, v in arrays.items() if v.dtype.kind in "biuf"})
    )


def filter_bank(source, output):
    index, arrays = read_bank(source)
    fault, bad = classify(arrays)
    arrays.update(at_fault=fault, kinematic_infeasible=bad)
    reasons = {
        k: arrays[k] for k in ("at_fault", "kinematic_infeasible", "adversary_offroad", "log_drift")
    }
    keep = ~np.logical_or.reduce(list(reasons.values()))
    report = dict(
        input=len(keep),
        kept=int(keep.sum()),
        excluded={k: int(v.sum()) for k, v in reasons.items()},
        drift="stored CP2 flag (4 m)",
        fault="1.5 s intrusion rule, approximate contact",
        kinematics="provisional 10 Hz limits",
    )
    entries = [
        dict(
            r,
            at_fault=False,
            kinematic_infeasible=False,
            realism_penalty=False,
            not_at_fault_collision=True,
        )
        for r, ok in zip(index["entries"], keep, strict=True)
        if ok
    ]
    arrays["realism_penalty"] = ~keep
    out = {k: v[keep] for k, v in arrays.items()}
    index.update(
        count=len(entries),
        entries=entries,
        filter=report,
        fields={k: dict(shape=list(v.shape), dtype=str(v.dtype)) for k, v in out.items()},
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **out)
    sidecar = output.with_suffix(".json")
    write_metrics_json(sidecar, index)
    return dict(**report, npz_bytes=output.stat().st_size, json_bytes=sidecar.stat().st_size)
