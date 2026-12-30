"""TEST ONLY. Tiny CPU scenes and mock checkpoints."""

import json
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crashhunter.adversary import env
from crashhunter.config import CP1PlannerConfig, CP3Config, DataConfig, cp2_real_config
from crashhunter.features import features
from crashhunter.fixtures.synthetic_scenes import batch_scenes, make_scene
from crashhunter.planners import bc
from crashhunter.train import ppo, robust

C = CP3Config(data=DataConfig(horizon=2), num_envs=4, bank_fraction=0.5, epochs=1, minibatches=2)
A = replace(cp2_real_config(), horizon=2, num_envs=1, decision_interval=2)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    cfg = CP1PlannerConfig(hidden_sizes=(8,))
    path = tmp_path_factory.mktemp("mock") / "bc.msgpack"
    bc.save(path, bc.initialize(cfg, 1).params, cfg)
    return bc.load(path)


def test_kl():
    x = jnp.zeros(20)
    ls = x + jnp.log(0.3)
    assert robust.kl(x, ls, x, 0.3) == 0
    value, grad = jax.value_and_grad(robust.kl)(x + 0.3, ls + jnp.log(2.0), x, 0.3)
    assert float(value) == pytest.approx(10 * (4 - np.log(4)))
    assert jnp.all(grad > 0)


def test_mix():
    def draw():
        return robust.mix(np.random.default_rng(5), CP3Config(), 100, 10)

    ids, live, counts = draw()
    assert counts == dict(normal=64, live=48, bank=16)
    assert live.sum() == 48 and (ids >= 100).sum() == 16
    np.testing.assert_array_equal(ids, draw()[0])


def test_init(checkpoint, tmp_path):
    scene = make_scene("straight")
    path = tmp_path / "robust.msgpack"
    robust.save(path, robust.initialize(checkpoint, C), checkpoint["spec"])
    loaded = robust.load(path)
    np.testing.assert_array_equal(
        bc.predictor(loaded)(features(scene)), bc.predictor(checkpoint)(features(scene))
    )
    np.testing.assert_array_equal(
        bc.planner(loaded)(scene).data, bc.planner(checkpoint)(scene).data
    )


def test_bank(checkpoint):
    scene = jax.device_get(make_scene("straight"))
    track = {"adversary_" + k: np.array([1.0, 2.0]) for k in ("x", "y", "yaw", "vel_x", "vel_y")}
    track["adversary_valid"] = np.ones(2, bool)
    s, _ = env.reset(robust.bank_scene(scene, 2, track), A)
    step = jax.jit(
        lambda s: env.step(s, jnp.zeros(2), A, live=False, planner=bc.planner(checkpoint))[0]
    )
    for speed in (2.0, 0.0):
        s = step(s)
        tr = s.scene.current_sim_trajectory
        assert tr.x[2, 0] == 2 and tr.vel_y[2, 0] == speed


def test_fit(checkpoint):
    pool = jax.device_get(batch_scenes(make_scene("straight")))
    _, stats = robust.fit(pool, pool, checkpoint, ppo.initialize(0), C, A, 2)
    assert len(stats["history"]) == 2
    for row in stats["history"]:
        assert np.isfinite(row["loss"]) and row["kl"] >= 0


def test_evaluation(checkpoint, tmp_path):
    from crashhunter.eval import runner

    entries = [dict(scenario_id=k, candidate=k != "c", adversary_index=2) for k in "abc"]
    assert runner.split(entries, {"b"}) == dict(held_out=[0, 2], seen_bank=[1])
    scene = make_scene("straight")
    pool = jax.device_get(batch_scenes(scene, scene, scene))
    planner = bc.planner(checkpoint)
    params = ppo.initialize(1)
    path = tmp_path / "evaluation.json"
    runner.evaluate(
        pool, entries, {"b"}, dict(bc=planner, robust=planner), params, params, C, A, {}, path
    )
    report = json.loads(path.read_text())
    assert report["meta"]["N"] == dict(normal=2, frozen_adversary=1, retrained_adversary=1)
    assert report["seen_bank"]["normal"]["N"] == 1
    assert report["tolerance"]["passed"]
    for mode, result in report["held_out"].items():
        assert result["paired_difference"]["progress"]["ci95"] == [0, 0]
        assert len(result["robust"]["collision_categories"]) == 4
        assert result["bc"]["not_at_fault_collision"]["n"] == result["N"]
        if mode != "normal":
            assert "at_fault_share" in result["bc"]
    normal = report["held_out"]["normal"]
    normal["robust"]["progress"]["mean"] -= 0.03
    assert not runner.tolerance(normal, C.tolerance)["passed"]


def test_pack(tmp_path, monkeypatch):
    import tarfile

    from crashhunter.pipelines import cp3

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GIT_COMMIT", "mock")
    monkeypatch.setattr(cp3.cp2.subprocess, "check_output", lambda *a, **kw: "mock")
    paths = [
        cp3.RESULT,
        cp3.EGO,
        cp3.ADV,
        cp3.EGO.with_suffix(".losses.json"),
        cp3.ADV.with_suffix(".losses.json"),
    ]
    for path in paths:
        path.parent.mkdir(exist_ok=True)
        path.touch()
    for split in cp3.cp2.SPLITS:
        (tmp_path / split).mkdir()
        (tmp_path / split / "index.json").touch()
    times = tmp_path / "times"
    times.write_text("train 1\n")
    log = tmp_path / "log"
    log.touch()
    archive = tmp_path / "out.tar.gz"
    cp3.pack(tmp_path, times, log, archive)
    with tarfile.open(archive) as tar:
        assert set(map(str, paths)) <= set(tar.getnames())
        assert json.load(tar.extractfile("run_info.json"))["git_commit"] == "mock"


def test_full_validation_cache(tmp_path, monkeypatch):
    from crashhunter.adversary import cache
    from crashhunter.pipelines import cp3

    scene = make_scene("straight")
    log = scene.log_trajectory
    rejected = scene.replace(log_trajectory=log.replace(valid=log.valid.at[2, 90].set(False)))
    manifest = dict(sha256="mock", count=2, scenario_ids=["seen", "normal"])
    monkeypatch.setattr(cp3, "load_manifest", lambda *args: manifest)
    monkeypatch.setattr(cp3, "scenes", lambda *args: [("seen", scene), ("normal", rejected)])
    index = cp3.index_for(tmp_path, "validation", C.data, True)
    monkeypatch.setattr(cp3, "scenes", lambda *args: pytest.fail("re-read valid cache"))
    assert cp3.index_for(tmp_path, "validation", C.data, True) == index
    directory = tmp_path / "validation"
    assert index["qualified"] == 1 and cache.load(directory, index).shape == (2,)
    track = {"adversary_" + k: np.ones((1, 2)) for k in ("x", "y", "yaw", "vel_x", "vel_y")}
    arrays = dict(
        track,
        scenario_id=np.array(["seen"]),
        adversary_index=[2],
        adversary_id=[2],
        adversary_valid=np.ones((1, 2), bool),
    )
    bank = cp3.replay_pool(directory, index, arrays)
    assert bank.shape == (1,) and bank.log_trajectory.x[0, 2, 90] == 1
