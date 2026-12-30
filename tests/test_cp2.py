"""TEST ONLY. Tiny synthetic CP2 checks."""

import json
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crashhunter.adversary import cache, env, rewards
from crashhunter.adversary.candidates import candidate
from crashhunter.config import CP1PlannerConfig, cp2_real_config
from crashhunter.eval.adversary import FLAGS, evaluate, mine
from crashhunter.fixtures.synthetic_scenes import make_scene
from crashhunter.planners import bc
from crashhunter.train import cached, ppo

CFG = replace(
    cp2_real_config(), num_envs=1, horizon=3, rollout_length=3, decision_interval=2, epochs=1
)


def test_candidates():
    scene = make_scene("straight")
    log = scene.log_trajectory
    assert candidate(scene) == (True, "qualified")
    for reason, change in dict(
        ego_invalid=dict(valid=log.valid.at[0, 10].set(False)),
        no_vehicle=dict(valid=log.valid.at[1:, 10].set(False)),
        too_far=dict(x=log.x.at[1:, 10].set(100)),
        invalid_horizon=dict(valid=log.valid.at[2, 90].set(False)),
        stationary=dict(vel_x=log.vel_x.at[2].set(0)),
    ).items():
        assert candidate(scene.replace(log_trajectory=log.replace(**change))) == (False, reason)
    assert candidate(scene.replace(log_trajectory=log.replace(vel_x=log.vel_x.at[2, 10].set(0))))[0]


@pytest.fixture(scope="module")
def planner(tmp_path_factory):
    path = tmp_path_factory.mktemp("bc") / "mock.msgpack"
    cfg = CP1PlannerConfig(hidden_sizes=(8,))
    bc.save(path, bc.initialize(cfg, 1).params, cfg)
    return bc.planner(bc.load(path))


def test_bc_env(planner):
    scene = make_scene("straight")
    s, _ = env.reset(scene, CFG)
    step = jax.jit(lambda s: env.step(s, jnp.zeros(2), CFG, planner=planner))
    for _ in range(3):
        s, o, r, _, info = step(s)
        assert np.isfinite(o).all() and r == pytest.approx(
            float(rewards.combine_rewards(info, CFG))
        )
    assert 10 < s.scene.current_sim_trajectory.x[0, 0] < 13
    assert set(info) == {
        "ego_collision",
        "ego_offroad",
        "front_progress",
        "adversary_at_fault",
        "kinematic_infeasible",
        "adversary_offroad",
        "log_drift",
    }
    for k in info:
        reward = rewards.combine_rewards({key: key == k for key in info}, CFG)
        assert reward > 0 if k.startswith("ego") or k == "front_progress" else reward < 0
    data, _ = jax.jit(lambda p, s: ppo.episode(p, s, jax.random.key(0), CFG, 3, planner=planner))(
        ppo.initialize(0), scene
    )
    assert data["obs"].shape == (2, 10)
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(data))


def test_cache_eval(tmp_path, planner):
    scene = make_scene("straight").replace(sdc_paths=None)
    log = scene.log_trajectory
    invalid = scene.replace(log_trajectory=log.replace(valid=log.valid.at[2, 90].set(False)))
    idx = cache.build([("a", scene), ("b", scene), ("c", invalid)], tmp_path, "mock", 1)
    assert (
        idx["total"] == 3 and idx["qualified"] == 2 and idx["reason_counts"]["invalid_horizon"] == 1
    )
    pool = cache.load(tmp_path, json.loads((tmp_path / "index.json").read_text()))
    jax.tree.map(lambda x, y: np.testing.assert_array_equal(x[0], y), pool, scene)
    params, stats = cached.fit(pool, np.arange(2), CFG, planner, 60, 1)
    assert stats["iterations"] == 1
    out = tmp_path / "eval.json"
    trace = tmp_path / "trace.npz"
    evaluate(params, pool, idx["entries"], CFG, planner, dict(git_commit="test"), out, trace)
    result = json.loads(out.read_text())
    assert result["meta"]["steps_per_second"] > 0
    for k in ("trained", "replay"):
        assert result[k]["ego_collision"]["n"] == 2
        assert len(result[k]["collision_categories"]) == 4
        assert set(FLAGS) <= result[k]["scenarios"][0].keys()
        row = result[k]["scenarios"][0]
        assert row["log_drift"] == (row["max_path_deviation_m"] > CFG.drift_threshold_m)
        assert "max_time_divergence_m" in row and "not_at_fault_collision" in row
        assert result[k]["not_at_fault_collision"]["n"] == 2
    bank = tmp_path / "bank.npz"
    mine(result, trace, bank)
    assert json.loads(bank.with_suffix(".json").read_text())["count"] == 0
    for row in result["trained"]["scenarios"]:
        row.update(collided=True, first_collision_step=13, category="side")
    result["replay"]["scenarios"][1]["collided"] = True
    mine(result, trace, bank)
    index = json.loads(bank.with_suffix(".json").read_text())
    with np.load(bank) as data:
        assert index["count"] == 1 and index["schema_version"] == 1
        assert set(data.files) == index["fields"].keys()
        assert data["scenario_id"].tolist() == ["a"]
        assert data["actions"].shape == (1, 3, 2) and data["actions"].dtype == np.float32
        assert data["ego_valid"].dtype == bool and data["adversary_x"].shape == (1, 4)


def test_train_holdout(monkeypatch):
    from types import SimpleNamespace

    seen = []

    def fit(pool, indices, c, *args):
        seen.append(indices)
        return c.lr, {}

    def score(lr, scenes, **kwargs):
        return dict(ego_collision=np.array([True]), realism_penalty=np.array([lr > 1e-4]))

    monkeypatch.setattr(cached, "fit", fit)
    monkeypatch.setattr(cached, "batch", lambda pool, ids: ids)
    monkeypatch.setattr(ppo, "evaluate", score)
    report = cached.tune(SimpleNamespace(shape=(20,)), CFG, None, 1, 1)
    assert report["selected_lr"] == 1e-4
    assert len(seen) == 2 and len(report["held_out_indices"]) == 1
    for split in seen:
        assert len(split) == 19 and set(split).isdisjoint(report["held_out_indices"])


def test_pack(tmp_path, monkeypatch):
    import tarfile

    from crashhunter.pipelines import cp2

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GIT_COMMIT", "test")
    monkeypatch.setattr(cp2.subprocess, "check_output", lambda *a, **kw: "mock")
    for key in ("PARAMS", "LOSSES", "TUNING", "RESULT", "CALIBRATION", "BANK"):
        path = tmp_path / key
        path.touch()
        monkeypatch.setattr(cp2, key, path)
    cp2.BANK.with_suffix(".json").touch()
    for s in cp2.SPLITS:
        (tmp_path / s).mkdir()
        (tmp_path / s / "index.json").touch()
    times = tmp_path / "times"
    times.write_text("cache\t1\n")
    log = tmp_path / "log"
    log.touch()
    archive = tmp_path / "out.tar.gz"
    cp2.pack(tmp_path, times, log, archive)
    with tarfile.open(archive) as tar:
        assert json.load(tar.extractfile("run_info.json"))["git_commit"] == "test"
        assert "cache/training/index.json" in tar.getnames()
        assert any(name.endswith("CALIBRATION") for name in tar.getnames())
