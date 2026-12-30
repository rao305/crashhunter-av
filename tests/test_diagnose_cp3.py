import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

diag = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/diagnose_cp3.py"))


def test_windows():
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
    rows = [dict.fromkeys(keys, i / 1000) for i in range(400)]
    for r in rows:
        r["offroad"] = -2 * r["kl"]
    c = SimpleNamespace(kl_coef=0.1, collision_cost=3, offroad_cost=2)
    stats, slopes = diag["windows"](rows, c)
    assert stats["D1"]["weighted_kl"] == pytest.approx(0.00195)
    assert stats["first200"]["collision_reward"] == pytest.approx(-0.2985)
    assert stats["last200"]["offroad_rate"] == pytest.approx(0.2995)
    assert slopes["offroad_rate"] == pytest.approx(1)


def test_replay():
    c = SimpleNamespace(seed=3, num_envs=8, adv_fraction=0.5, bank_fraction=0.75)
    rng = np.random.default_rng(c.seed)
    draws = []
    for _ in range(7):
        rng.integers(11, size=5)
        draws.extend(rng.integers(2, size=3))
    assert diag["replay"](c, 11, 2, 7) == np.bincount(draws).tolist()


def test_power():
    p = diag["power"](30)
    assert (p["mcnemar"], p["bootstrap"]) == (6, 4)
    assert p["intervals"][0]["exact"][1] == pytest.approx(1 - 0.025 ** (1 / 30))
    assert p["intervals"][15]["bootstrap_half"] == pytest.approx(5 / 30)
