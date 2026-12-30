"""TEST ONLY. Tiny CPU scenes and mock checkpoints."""

import json
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from waymax import datatypes as dt

from crashhunter.adversary import env
from crashhunter.config import CP1PlannerConfig, CP3Config, DataConfig, cp2_real_config
from crashhunter.features import features
from crashhunter.fixtures.synthetic_scenes import batch_scenes, make_scene
from crashhunter.planners import bc, tracking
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


def test_metre_penalty():
    def penalty(coef, sigma):
        return float(coef * robust.kl(jnp.ones(1), jnp.log(sigma), jnp.zeros(1), sigma))

    assert penalty(C.kl_coef, C.sigma0) / penalty(0.1, 0.3) == pytest.approx(0.5)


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
    bank = robust.bank_scene(scene, 2, track)
    s, obs = env.reset(bank, A)
    ids, live, counts = robust.mix(np.random.default_rng(0), replace(C, bank_live=True), 1, 1)
    assert counts["bank"] == 1 and ids[-1] == 1 and live[-1]
    controlled = s
    held = ppo.model.apply(ppo.initialize(0), obs)[0]
    for _ in range(A.horizon):
        controlled, obs, _, done, _ = env.step(
            controlled, ppo.controls(held, obs[6]), A, live=live[-1], planner=bc.planner(checkpoint)
        )
        assert controlled.index == 2 and controlled.scene.current_sim_trajectory.x[2, 0] != 2
    assert done
    step = jax.jit(
        lambda s: env.step(s, jnp.zeros(2), A, live=False, planner=bc.planner(checkpoint))[0]
    )
    for speed in (2.0, 0.0):
        s = step(s)
        tr = s.scene.current_sim_trajectory
        assert tr.x[2, 0] == 2 and tr.vel_y[2, 0] == speed


def test_fit(checkpoint):
    pool = jax.device_get(batch_scenes(make_scene("straight")))
    _, stats = robust.fit(
        pool,
        jax.device_get(batch_scenes(_collision_scene(False))),
        checkpoint,
        ppo.initialize(0),
        C,
        A,
        2,
    )
    assert len(stats["history"]) == 2
    for row in stats["history"]:
        sources = row["by_source"]
        assert sources["bank"]["collision_not_at_fault"] == 1
        assert sources["normal"]["collision_not_at_fault"] == 0
        for key in ("collision_not_at_fault", "collision_at_fault", "offroad", "progress"):
            total = sum(n * sources[k][key] for k, n in row["sources"].items())
            assert total / C.num_envs == pytest.approx(row[key], abs=1e-6)
        assert np.isfinite(row["loss"]) and row["kl"] >= 0


def test_evaluation(checkpoint, tmp_path):
    from crashhunter.eval import runner

    entries = [dict(scenario_id=k, candidate=k != "c", adversary_index=2) for k in "abcd"]
    assert runner.split(entries, {"b"}) == dict(held_out=[0, 2, 3], seen_bank=[1])
    scene = make_scene("straight")
    pool = jax.device_get(batch_scenes(scene, scene, scene, scene))
    planner = bc.planner(checkpoint)
    params = ppo.initialize(1)
    path = tmp_path / "evaluation.json"
    runner.evaluate(
        pool,
        entries,
        {"b"},
        dict(bc=planner, robust=planner),
        params,
        params,
        C,
        A,
        {},
        path,
        {"d"},
    )
    report = json.loads(path.read_text())
    assert report["meta"]["N"] == dict(normal=2, frozen_adversary=1, retrained_adversary=1)
    assert report["seen_bank"]["normal"]["N"] == 1
    for mode in report["held_out"]:
        pair = report["held_out_bank"][mode]["primary"]["not_at_fault_collision"]
        assert pair["bc"]["n"] == pair["robust"]["n"] == 1
        assert pair["bc_only"] == pair["robust_only"] == 0
        assert pair["mcnemar_p"] == 1 and pair["paired_difference"]["ci95"] == [0, 0]
    assert report["tolerance"]["passed"]
    for mode, result in report["held_out"].items():
        assert result["paired_difference"]["progress"]["ci95"] == [0, 0]
        assert len(result["robust"]["collision_categories"]) == 4
        assert result["bc"]["not_at_fault_collision"]["n"] == result["N"]
        if mode != "normal":
            assert "at_fault_share" in result["bc"]
            primary = result["primary"]["not_at_fault_collision"]
            assert primary["bc"] == result["bc"]["not_at_fault_collision"]
            assert primary["robust"] == result["robust"]["not_at_fault_collision"]
            assert (
                primary["paired_difference"]
                == result["paired_difference"]["not_at_fault_collision"]
            )
            for side in (primary["bc"], primary["robust"]):
                assert set(side) == {"count", "n", "rate", "ci95"}
            assert set(primary["paired_difference"]) == {"mean", "ci95", "n"}
        else:
            assert "primary" not in result
    assert set(report["done_criteria"]) == {"definition", "modes", "tolerance_passed", "passed"}
    assert "95%" in report["done_criteria"]["definition"]
    # robust == BC here, so no mode beats and the run cannot pass.
    assert report["done_criteria"]["tolerance_passed"]
    assert not report["done_criteria"]["passed"]
    for mode in ("frozen_adversary", "retrained_adversary"):
        assert report["done_criteria"]["modes"][mode] == dict(
            difference=0.0, ci95=[0.0, 0.0], beats=False
        )
    normal = report["held_out"]["normal"]
    normal["robust"]["progress"]["mean"] -= 0.03
    assert not runner.tolerance(normal, C.tolerance)["passed"]


def test_done_criteria():
    from crashhunter.eval.runner import done_criteria

    def paired(mean, lo, hi):
        return dict(mean=mean, ci95=[lo, hi], n=1)

    both = dict(
        frozen_adversary=paired(-0.05, -0.10, -0.01),
        retrained_adversary=paired(-0.03, -0.06, -0.01),
    )

    # CI upper bound below zero in both modes -> each beats and pass with tolerance.
    result = done_criteria(both, True)
    assert result["tolerance_passed"] and result["passed"]
    assert result["modes"]["frozen_adversary"] == dict(
        difference=-0.05, ci95=[-0.10, -0.01], beats=True
    )
    assert result["modes"]["retrained_adversary"]["beats"]

    # CI upper bound at/above zero for one mode -> no beat there, overall fail.
    result = done_criteria(
        dict(
            frozen_adversary=paired(0.0, -0.01, 0.00),
            retrained_adversary=paired(-0.03, -0.06, -0.01),
        ),
        True,
    )
    assert not result["modes"]["frozen_adversary"]["beats"]
    assert not result["passed"]

    # Both modes beat but the normal tolerance check fails -> overall fail.
    result = done_criteria(both, False)
    assert not result["tolerance_passed"] and not result["passed"]

    # Exactly one adversarial mode beaten -> overall fail even with tolerance.
    result = done_criteria(
        dict(
            frozen_adversary=paired(-0.05, -0.10, -0.01),
            retrained_adversary=paired(0.01, -0.02, 0.02),
        ),
        True,
    )
    assert result["modes"]["frozen_adversary"]["beats"]
    assert not result["modes"]["retrained_adversary"]["beats"]
    assert not result["passed"]

    # Definition records the configured CI level.
    assert "95%" in done_criteria(both, True, ci_level=0.95)["definition"]
    assert "90%" in done_criteria(both, True, ci_level=0.90)["definition"]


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
    monkeypatch.setenv("CP3_MINE_TRAIN", "1")
    monkeypatch.setenv("CP3_SELECT_EVERY", "120")
    paths.extend(
        [cp3.TRAIN_BANK, cp3.TRAIN_BANK.with_suffix(".json"), cp3.MINING_REPORT, cp3.FINAL]
    )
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
    monkeypatch.setenv("CP3_ADV_RETRAIN_SECONDS", "0")
    cp3.pack(tmp_path, times, log, archive)
    with tarfile.open(archive) as tar:
        assert not any("cp3_adversary" in name for name in tar.getnames())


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


def _collision_scene(behind):
    """Park the ego and park the selected adversary on top of it (not at fault)
    or 4 m directly behind it (a rear-end, at fault), so the first step collides."""
    scene = make_scene("straight")
    t = int(scene.timestep)
    ex, ey = float(scene.log_trajectory.x[0, t]), float(scene.log_trajectory.y[0, t])
    n = scene.log_trajectory.x.shape[1]
    parked = dict(
        x=jnp.full(n, ex),
        y=jnp.full(n, ey),
        vel_x=jnp.zeros(n),
        vel_y=jnp.zeros(n),
    )
    log = scene.log_trajectory.replace(
        x=scene.log_trajectory.x.at[0].set(parked["x"]),
        y=scene.log_trajectory.y.at[0].set(parked["y"]),
        vel_x=scene.log_trajectory.vel_x.at[0].set(parked["vel_x"]),
        vel_y=scene.log_trajectory.vel_y.at[0].set(parked["vel_y"]),
    )
    sim = scene.sim_trajectory.replace(
        x=scene.sim_trajectory.x.at[0].set(parked["x"]),
        y=scene.sim_trajectory.y.at[0].set(parked["y"]),
        vel_x=scene.sim_trajectory.vel_x.at[0].set(parked["vel_x"]),
        vel_y=scene.sim_trajectory.vel_y.at[0].set(parked["vel_y"]),
    )
    scene = dt.update_state_by_log(
        scene.replace(log_trajectory=log, sim_trajectory=sim, timestep=jnp.array(-1)), 11
    )
    st, _ = env.reset(scene, A)
    t = int(st.scene.timestep)
    ex = float(st.scene.sim_trajectory.x[0, t])
    ey = float(st.scene.sim_trajectory.y[0, t])
    dx = -4.0 if behind else 0.0
    sim = st.scene.sim_trajectory
    lg = st.scene.log_trajectory
    for tt in (t, t + 1):
        sim = sim.replace(x=sim.x.at[2, tt].set(ex + dx), y=sim.y.at[2, tt].set(ey))
        lg = lg.replace(x=lg.x.at[2, tt].set(ex + dx), y=lg.y.at[2, tt].set(ey))
    return st.scene.replace(sim_trajectory=sim, log_trajectory=lg)


def test_collision_at_fault_terms():
    """At-fault collisions earn no penalty; not-at-fault collisions earn -3."""
    scene = make_scene("straight")
    start = int(scene.timestep)
    previous = 0.0
    at_fault = dict(
        ego_collision=jnp.array(True),
        ego_offroad=jnp.array(False),
        adversary_at_fault=jnp.array(True),
    )
    not_at_fault = dict(
        ego_collision=jnp.array(True),
        ego_offroad=jnp.array(False),
        adversary_at_fault=jnp.array(False),
    )
    p_at, parts_at = robust.terms(scene, start, previous, at_fault, C)
    p_na, parts_na = robust.terms(scene, start, previous, not_at_fault, C)

    # Collision reward: only the not-at-fault count is charged.
    assert float(-C.collision_cost * parts_at["collision_not_at_fault"]) == 0.0
    assert bool(parts_at["collision_at_fault"])
    assert float(-C.collision_cost * parts_na["collision_not_at_fault"]) == -C.collision_cost
    assert not bool(parts_na["collision_at_fault"])
    # The progress term is unaffected by fault and is still credited on collision.
    assert p_at == p_na
    assert float(parts_at["progress"]) == pytest.approx(C.progress_weight * (p_at - previous))


def test_collision_termination(checkpoint):
    """Both at-fault and not-at-fault collisions terminate the episode loop."""
    model = bc.Policy(tuple(checkpoint["spec"]["hidden_sizes"]))
    tracker = tracking.Tracker(**checkpoint["spec"]["tracker"])
    params = robust.initialize(checkpoint, C)
    adversary = ppo.initialize(0)
    for behind in (False, True):
        scene = _collision_scene(behind)
        data, parts = robust.episode(
            params, adversary, scene, jnp.array(False), jax.random.key(0), C, A, model, tracker
        )
        assert bool(data["done"][0])  # terminated on the collision step
        assert bool(~data["mask"][1])  # padding after termination is masked
        if behind:
            assert float(parts["collision_not_at_fault"].sum()) == 0.0
            assert float(parts["collision_at_fault"].sum()) == 1.0
        else:
            assert float(parts["collision_not_at_fault"].sum()) == 1.0
            assert float(parts["collision_at_fault"].sum()) == 0.0


def test_stopped_exploration(checkpoint):
    params = robust.initialize(checkpoint, C)
    mean = robust.action_mean(jnp.zeros((10, 2)), C)
    noise = jax.random.normal(jax.random.key(0), (2000, mean.size))
    samples = mean + jnp.exp(params["log_std"]) * noise
    accel = jax.vmap(lambda z: tracking.control(robust.waypoints(z, C), 0.0)[0])(samples)
    assert accel.mean() < 0.01
    assert (accel == 0).mean() > 0.98


def test_deterministic_bc_control(checkpoint):
    scene = make_scene("straight")
    params = robust.initialize(checkpoint, C)
    planner = bc.planner(robust.policy(params, checkpoint["spec"]))
    expected = tracking.control(bc.predictor(checkpoint)(features(scene)), 10.0)
    np.testing.assert_array_equal(planner(scene).data[0], expected)
    # One metre per waypoint implies a 5 m/s target, with zero steering.
    points = jnp.stack((jnp.arange(1, 11), jnp.zeros(10)), axis=1)
    np.testing.assert_array_equal(tracking.control(points, 4.0), [2.0, 0.0])
    np.testing.assert_array_equal(robust.waypoints(robust.action_mean(points, C), C), points)


def test_holdout(tmp_path):
    import runpy

    from crashhunter.eval.cp2_bank import read_bank
    from crashhunter.eval.runner import discordance, split

    bank = tmp_path / "bank.npz"
    entries = [dict(scenario_id=k, candidate=True) for k in "abc"]
    np.savez(bank, scenario_id=list("abc"), actions=np.arange(3))
    bank.with_suffix(".json").write_text(json.dumps(dict(entries=entries)))
    spec = tmp_path / "split.json"
    spec.write_text(json.dumps(dict(train=["c", "a"], held_out_bank=["b"])))
    runpy.run_path("scripts/split_cp3_bank.py")["split_bank"](bank, spec, tmp_path)
    index, arrays = read_bank(tmp_path / "cp3_bank_train.npz")
    assert index["count"] == 2 and arrays["actions"].tolist() == [0, 2]
    assert json.loads((tmp_path / "held_out_bank.json").read_text()) == ["b"]
    with pytest.raises(ValueError):
        split(entries, {"b"}, {"b"})
    pair = discordance(np.array([1] * 6 + [0]), np.array([0] * 6 + [1]))
    assert pair == dict(bc_only=6, robust_only=1, mcnemar_p=0.125)


def test_skip_retrain(monkeypatch, tmp_path):
    from crashhunter.eval import runner
    from crashhunter.pipelines import cp3

    monkeypatch.setenv("CP3_ADV_RETRAIN_SECONDS", "0")
    c = cp3.run_config()
    assert c.adv_retrain_seconds == 0
    monkeypatch.setattr(runner, "compare", lambda *args: dict(N=1))
    monkeypatch.setattr(runner, "tolerance", lambda *args: dict(passed=True))
    output = tmp_path / "results.json"
    entries = [dict(scenario_id=k, candidate=True) for k in "abc"]
    runner.evaluate(None, entries, {"a"}, {}, {}, None, c, A, {}, output, {"b"})
    result = json.loads(output.read_text())
    for group in ("held_out", "seen_bank", "held_out_bank"):
        assert result[group]["retrained_adversary"] == dict(skipped=True)
    assert result["done_criteria"] == dict(passed=False, reason="retrained adversary not run")


def test_overrides(monkeypatch):
    from crashhunter.pipelines.cp3 import run_config

    values = dict(kl_coef=0, sigma0=0.1, lr=0.001, bank_fraction=0.6, adv_fraction=1, bank_live=1)
    for key, value in values.items():
        monkeypatch.setenv("CP3_" + key.upper(), str(value))
    config = run_config()
    assert config.bank_live is True and config.to_dict().items() >= values.items()
    for key, invalid in zip(values, ["-1", "0.01", "nan", "1.1", "-1", "true"], strict=True):
        name = "CP3_" + key.upper()
        monkeypatch.setenv(name, invalid)
        with pytest.raises(ValueError, match=name):
            run_config()
        monkeypatch.setenv(name, str(values[key]))


def test_selection(checkpoint):
    base = dict(collision=0.1, offroad=0.1, progress=0.8)

    def row(progress, attacked, **kw):
        return {**base, "progress": progress, "attacked_not_at_fault_collision": attacked, **kw}

    rejected = [row(0.9, 0, collision=0.111), row(0.91, 0, offroad=0.111), row(0.784, 0)]
    assert robust.best_snapshot(rejected, base) == 1
    assert (
        robust.best_snapshot(rejected + [row(0.8, 0.2), row(0.81, 0.2), row(0.95, 0.3)], base) == 4
    )
    scene = make_scene("straight")
    pool = jax.device_get(batch_scenes(scene, scene))
    params = robust.initialize(checkpoint, C)
    chosen, stats = robust.select(pool, [(1.0, 1, params)], checkpoint, ppo.initialize(0), C, A)
    assert chosen is params and stats["selected_iteration"] == 1
    assert stats["bc"]["progress"] == stats["snapshots"][0]["progress"]


def test_reserve_split(tmp_path):
    import runpy

    script = runpy.run_path("scripts/split_cp3_bank.py")
    ids = list("abcdefghij")
    arrays = dict(
        scenario_id=np.array(ids),
        category=np.array(list("aaaaaaabbb")),
        first_collision_step=np.array([11] * 5 + [21] * 5),
    )
    bank = tmp_path / "bank.npz"
    np.savez(bank, **arrays)
    bank.with_suffix(".json").write_text(
        json.dumps(dict(entries=[dict(scenario_id=i) for i in ids]))
    )
    out = tmp_path / "split.json"
    script["split_bank"](bank, None, tmp_path, 4, out)
    split = json.loads(out.read_text())
    assert split == script["stratify"]({k: v[::-1] for k, v in arrays.items()}, 4)
    held = set(split["held_out_bank"])
    assert sorted(split["train"] + split["held_out_bank"]) == ids
    assert [len(held & set(g)) for g in ("abcde", "fg", "hij")] == [2, 1, 1]


def test_reserve_bank(tmp_path, monkeypatch, checkpoint):
    from types import SimpleNamespace

    from flax import serialization

    from crashhunter.pipelines import cp3

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CP3_ADV_RETRAIN_SECONDS", "0")
    monkeypatch.setenv("CP3_BANK_LIVE", "1")
    for key, path in dict(
        BC_CHECKPOINT="bc",
        ADV_CHECKPOINT="adv",
        CP3_BANK="val.npz",
        CP3_TRAIN_BANK="extra.npz",
        CP3_HOLDOUT_BANK="held.json",
    ).items():
        monkeypatch.setenv(key, path)
    (tmp_path / "held.json").write_text('["h"]')
    (tmp_path / "bc").touch()
    (tmp_path / "adv").write_bytes(serialization.to_bytes({}))
    monkeypatch.setattr(bc, "load", lambda p: checkpoint)

    def index(root, split, *args):
        names = "vh" if split == "validation" else "t"
        return dict(
            manifest_sha256=split,
            entries=[dict(candidate=True, scenario_id=k, adversary_index=2) for k in names],
        )

    monkeypatch.setattr(cp3, "index_for", index)
    scene = jax.device_get(make_scene("straight"))
    monkeypatch.setattr(cp3.cache, "load", lambda *args: None)

    def selected(directory, index, lookup):
        name = "t" if directory.name == "training" else "v"
        assert name in lookup
        yield name, scene

    monkeypatch.setattr(cp3.cache, "selected", selected)

    def bank(path, names):
        np.savez(
            path,
            scenario_id=list(names),
            realism_penalty=np.zeros(len(names), bool),
            adversary_id=[2],
            adversary_index=[2],
        )
        path.with_suffix(".json").write_text(
            json.dumps(dict(entries=[dict(scenario_id=k) for k in names]))
        )

    bank(tmp_path / "val.npz", "v")
    for names in ("v", "h", "tt"):
        bank(tmp_path / "extra.npz", names)
        with pytest.raises(ValueError, match="overlaps|unique"):
            cp3.run(SimpleNamespace(stage="train"))
    bank(tmp_path / "extra.npz", "t")

    def fit(pool, bank, *args, **kwargs):
        assert bank.shape == (2,)
        return robust.initialize(checkpoint, C), dict(wall_seconds=1)

    monkeypatch.setattr(robust, "fit", fit)
    cp3.run(SimpleNamespace(stage="train"))
    calls = []
    monkeypatch.setattr(cp3.runner, "evaluate", lambda *args: calls.append(args))
    cp3.run(SimpleNamespace(stage="eval"))
    args = calls[0]
    assert args[2] == {"v"} and args[-1] == {"h"}
    assert args[8]["train_bank_scenes"] == 1 and "CP3_TRAIN_BANK" in args[8]["input_sha256"]


def test_training_mine(tmp_path, monkeypatch, checkpoint):
    from flax import serialization

    from crashhunter.pipelines import cp3

    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match="training cache"):
        cp3.mine_training(tmp_path, A)
    scene = make_scene("straight")
    cp3.cache.build([(k, scene) for k in "abc"], tmp_path / "training", "mock")
    monkeypatch.setattr(
        cp3, "load_manifest", lambda *args: dict(sha256="mock", count=3, scenario_ids=list("abc"))
    )
    monkeypatch.setenv("BC_CHECKPOINT", "bc")
    monkeypatch.setattr(bc, "load", lambda path: checkpoint)
    monkeypatch.setenv("ADV_CHECKPOINT", "adv")
    (tmp_path / "adv").write_bytes(serialization.to_bytes({}))

    def rollouts(params, pool, entries, a, planner, trace):
        tracks = {
            f"{prefix}_{field}": np.ones((3, 3), bool if field == "valid" else float)
            for prefix in ("adversary", "ego")
            for field in cp3.adversary.FIELDS
        }
        np.savez(trace, scenario_id=list("abc"), actions=np.zeros((3, 2, 2)), **tracks)
        for mode, hits in (("trained", "abc"), ("replay", "b")):
            rows = [
                dict(
                    scenario_id=k,
                    adversary_index=2,
                    adversary_id=2,
                    collided=k in hits,
                    first_collision_step=11,
                    category="side",
                    realism_penalty=k == "c",
                    at_fault=False,
                    adversary_offroad=False,
                    kinematic_infeasible=False,
                    log_drift=k == "c",
                )
                for k in "abc"
            ]
            yield mode, rows, 6, 1.0

    monkeypatch.setattr(cp3.adversary, "paired_rollouts", rollouts)
    cp3.mine_training(tmp_path, A)
    report = json.loads(cp3.MINING_REPORT.read_text())
    assert report["mined_candidates"] == 2 and report["excluded"]["log_drift"] == 1
    assert cp3.filtered_bank(cp3.TRAIN_BANK)[0] == {"a"}


def test_snapshot_interval(monkeypatch, checkpoint):
    from types import SimpleNamespace

    pool = jax.device_get(batch_scenes(make_scene("straight")))
    monkeypatch.setattr(robust, "iteration", lambda state, *args: (state, {}))
    for interval, expected in ((0, []), (3, [2, 3])):
        ticks = iter([0, 1, 1, 3, 3, 4, 4])
        monkeypatch.setattr(robust, "time", SimpleNamespace(monotonic=ticks.__next__))
        snapshots = []
        robust.fit(
            pool,
            pool,
            checkpoint,
            None,
            replace(C, select_every=interval),
            A,
            3,
            snapshots=snapshots,
        )
        assert [i for _, i, _ in snapshots] == expected
