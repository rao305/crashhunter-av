"""Validation cache calibration for the selected replay adversary."""

import json

import numpy as np

from crashhunter.adversary.motion import signals
from crashhunter.eval.metrics import write_metrics_json


def calibrate(directory, output, c):
    index = json.loads((directory / "index.json").read_text())
    ids = np.array([r["adversary_index"] for r in index["entries"]], dtype=int)
    offset = 0
    samples = {}
    for file in index["shards"]:
        with np.load(directory / file) as shard:
            n = len(shard["timestep"])
            key = (np.arange(n), ids[offset : offset + n], slice(10, 11 + c.horizon))
            vx, vy, yaw, valid = (
                shard["log_trajectory." + k][key] for k in ("vel_x", "vel_y", "yaw", "valid")
            )
        speed = np.hypot(vx, vy)
        for name, values in signals(speed, yaw, valid & (speed >= c.min_speed_mps), c).items():
            a = np.asarray(values)
            samples.setdefault(name, []).append(a[np.isfinite(a)])
        offset += n
    if offset != index["qualified"] or not offset:
        raise ValueError("Empty or incomplete validation cache")
    report = dict(
        scenarios=offset, min_speed_mps=c.min_speed_mps, manifest_sha256=index["manifest_sha256"]
    )
    for name, parts in samples.items():
        x = np.concatenate(parts)
        report[name] = dict(
            n=x.size,
            **{f"p{q}": float(np.percentile(x, q)) if x.size else None for q in (50, 90, 99, 99.9)},
        )
    write_metrics_json(output, report)
    return report
