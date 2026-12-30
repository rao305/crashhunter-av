"""Small synthetic CP2 metric and archive regressions."""

import json
import runpy
import sys

import jax.numpy as jnp
import numpy as np
import pytest

from crashhunter.adversary import motion
from crashhunter.config import cp2_real_config
from crashhunter.eval.adversary import FLAGS, deviations, summary
from crashhunter.eval.bootstrap import bootstrap_ci
from crashhunter.eval.calibration import calibrate

C = cp2_real_config()


@pytest.mark.parametrize(
    "x,start,end,ego,adv,expected",
    [
        (-4, 0, 0, 0, 0, True),
        (4, 0, 0, 0, 0, False),
        (4.5, 3, 0, 0, -2, True),
        (1, 3, 1.5, 0, -1, True),
        (1, 3, 1.5, 1, 0, False),
    ],
)
def test_fault(x, start, end, ego, adv, expected):
    ones = jnp.ones(16)
    assert (
        bool(
            motion.fault(
                x * ones, jnp.linspace(start, end, 16), ego * ones, adv * ones, 10 * ones, ones > 0
            )
        )
        == expected
    )


def test_motion_limits():
    def check(speed, yaw=None, action=None):
        s = jnp.array(speed, dtype=float)
        return motion.infeasible(
            s, jnp.zeros_like(s) if yaw is None else jnp.array(yaw), s >= 0, C, action
        )

    assert not check([1] * 5, jnp.arange(5) * 0.03)
    assert not check([1] * 5, [0, 0.1, -0.1, 0.2, -0.2])
    assert not check([2.5] * 5, jnp.arange(5) * 0.07500002)
    assert not check([5] * 5, [3.14, -3.14, 3.14, -3.14, 3.14])
    assert not check([5, 5, 5, 6, 7])
    assert check([5, 5, 6, 7, 8])
    assert check([5, 5, 5, 5, 30])
    assert check([5] * 5, action=jnp.array([4.0, 0.0]))
    assert not check([5, 6, -1, 7, 8])


def test_archive_scripts(tmp_path, monkeypatch):
    rows = [
        dict.fromkeys(FLAGS, False)
        | dict(
            scenario_id=name,
            collided=True,
            category="side",
            realism_penalty=False,
            ego_offroad=False,
            max_divergence_m=25.0,
        )
        for name in "ab"
    ]
    tracks = dict(
        scenario_id=np.array(list("ab")),
        actions=np.zeros((2, 4, 2)),
        first_collision_step=np.full(2, 14),
        **{k: np.zeros(2, bool) for k in (*FLAGS, "realism_penalty")},
    )
    for p in ("ego", "adversary"):
        for field in ("x", "y", "yaw", "vel_x", "vel_y", "valid"):
            tracks[p + "_" + field] = np.full((2, 5), True if field == "valid" else 0.0)
    tracks["adversary_x"][:] = [[-4], [4]]
    np.savez(tmp_path / "cp2_bank.npz", **tracks)
    (tmp_path / "cp2_bank.json").write_text(json.dumps(dict(entries=rows)))
    bank = tmp_path / "out.npz"

    def run(script, *args):
        monkeypatch.setattr(sys, "argv", [script, *map(str, args)])
        runpy.run_path("scripts/" + script + ".py", run_name="__main__")

    run("filter_cp2_bank", tmp_path, "--output", bank)
    with np.load(bank) as out:
        assert out["scenario_id"].tolist() == ["b"]
    assert json.loads(bank.with_suffix(".json").read_text())["filter"]["excluded"]["at_fault"] == 1
    source = tmp_path / "eval.json"
    source.write_text(
        json.dumps(
            dict(
                trained=dict(scenarios=rows),
                replay=dict(scenarios=[dict(r, collided=False, category=None) for r in rows]),
            )
        )
    )
    target = tmp_path / "report.json"
    run("recompute_cp2_metrics", source, "--bank", tmp_path, "--output", target)
    result = json.loads(target.read_text())["trained"]
    assert result["not_at_fault_collision"] == dict(
        n=2, count=1, rate=0.5, ci95=list(bootstrap_ci([0, 1])[1:])
    )
    assert result["not_at_fault_categories"]["side"] == result["not_at_fault_collision"]
    assert result["time_over_20m_without_drift"] == 2
    assert (
        summary([dict(rows[0], max_path_deviation_m=3, max_time_divergence_m=25)])[
            "max_path_deviation_m"
        ]["maximum"]
        == 3
    )


def test_calibration(tmp_path):
    (tmp_path / "index.json").write_text(
        json.dumps(
            dict(
                entries=[dict(adversary_index=0)],
                qualified=1,
                manifest_sha256="test",
                shards=["s.npz"],
            )
        )
    )
    speed = np.full((1, 1, 16), 5.0)
    speed[..., 10] = 1
    np.savez(
        tmp_path / "s.npz",
        timestep=[10],
        **{
            "log_trajectory." + k: v
            for k, v in dict(vel_x=speed, vel_y=speed * 0, yaw=speed * 0, valid=speed > 0).items()
        },
    )
    result = calibrate(tmp_path, tmp_path / "stats.json", C)
    assert result["jerk"]["n"] == 3
    assert result["accel"]["n"] == 4 and result["curvature"]["p99.9"] == 0


@pytest.mark.parametrize("path,flag", [(0.0, False), (4.0, False), (4.1, True)])
def test_deviations(path, flag):
    d = deviations(
        jnp.array([path, 99]),
        jnp.array([True, False]),
        jnp.array([0, 25, 99]),
        jnp.array([True, True, False]),
        4.0,
    )
    assert d["max_path_deviation_m"] == pytest.approx(path)
    assert bool(d["log_drift"]) == flag
    assert d["max_time_divergence_m"] == 25
