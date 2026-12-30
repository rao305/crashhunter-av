"""TEST ONLY. Synthetic CP4 (bc-robust) comparison fixtures and a local cache."""

import hashlib
import json
import runpy

import imageio.v2 as imageio
import jax.numpy as jnp
import pytest
from flax import serialization
from waymax import datatypes

from crashhunter.adversary import cache
from crashhunter.config import CP1PlannerConfig, CP3Config
from crashhunter.eval.adversary import scenario_row, simulate
from crashhunter.fixtures.synthetic_scenes import make_scene
from crashhunter.planners import bc
from crashhunter.train import robust
from crashhunter.train.ppo import initialize

cli = runpy.run_path("scripts/render_cp2_clips.py")

# Tiny deterministic evaluation settings so the CP2 adversary rollout stays
# quick on CPU; the comparison renderer reuses them through --cp3-results.
CONFIGS = {"horizon": 3, "num_envs": 1, "decision_interval": 1}


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cp4_checkpoints")
    cfg = CP1PlannerConfig(hidden_sizes=(8,))
    bc_path = tmp / "bc.msgpack"
    bc.save(bc_path, bc.initialize(cfg, 1).params, cfg)
    loaded = bc.load(bc_path)
    robust_path = tmp / "robust.msgpack"
    robust.save(robust_path, robust.initialize(loaded, CP3Config()), loaded["spec"])
    adv_path = tmp / "adversary.msgpack"
    adv_path.write_bytes(serialization.to_bytes(initialize(0)))
    return bc_path, robust_path, adv_path


def collision_scene():
    scene = make_scene("straight")
    tr = scene.log_trajectory
    log = tr.replace(
        x=tr.x.at[2, 10].set(5), y=tr.y.at[2, 10].set(0), vel_x=tr.vel_x.at[2, 10].set(20)
    )
    return datatypes.update_state_by_log(
        scene.replace(log_trajectory=log, timestep=jnp.array(-1)), 11
    )


def build_cache(tmp_path):
    directory = tmp_path / "validation"
    cache.build([("test", collision_scene())], directory, "test")
    return directory


def cp3_results(tmp_path):
    path = tmp_path / "cp3.json"
    path.write_text(json.dumps({"meta": {"configs": {"adversary": CONFIGS}}}))
    return path


def compare_args(checkpoints, directory, cp3, out, *, report_only=False):
    bc_path, robust_path, adv_path = checkpoints
    args = [
        "--compare",
        "bc-robust",
        "--ids",
        "test",
        "--bc-checkpoint",
        str(bc_path),
        "--robust-checkpoint",
        str(robust_path),
        "--adversary-checkpoint",
        str(adv_path),
        "--cp3-results",
        str(cp3),
        "--source",
        "cache",
        "--cache-dir",
        str(directory),
        "--out",
        str(out),
    ]
    if report_only:
        args.append("--report-only")
    return args


def test_compare_and_report(tmp_path, checkpoints):
    directory = build_cache(tmp_path)
    cp3 = cp3_results(tmp_path)
    bc_path, robust_path, adv_path = checkpoints

    rendered = tmp_path / "rendered"
    cli["main"](compare_args(checkpoints, directory, cp3, rendered))

    clips = json.loads((rendered / "clips.json").read_text())
    assert clips["mode"] == "bc-robust"
    assert clips["bc_checkpoint_sha256"] == hashlib.sha256(bc_path.read_bytes()).hexdigest()
    assert clips["robust_checkpoint_sha256"] == hashlib.sha256(robust_path.read_bytes()).hexdigest()
    assert clips["adversary_checkpoint_sha256"] == hashlib.sha256(adv_path.read_bytes()).hexdigest()
    (clip,) = clips["clips"]
    assert clip["scenario_id"] == "test" and clip["seed"] == 0
    for side in ("bc", "robust"):
        row = clip[side]
        for key in ("collided", "not_at_fault_collision", "at_fault"):
            assert isinstance(row[key], bool)
        assert row["not_at_fault_collision"] == (row["collided"] and not row["at_fault"])
    assert clip["save"] == (clip["bc"]["not_at_fault_collision"] and not clip["robust"]["collided"])

    path = rendered / "test_seed0.mp4"
    assert clip["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    with imageio.get_reader(path) as reader:
        assert clip["frames"] > 0 and reader.count_frames() == clip["frames"]
        assert reader.get_data(0).shape == (720, 1280, 3)

    # --report-only writes the same per-scene rows without encoding any video.
    reported = tmp_path / "reported"
    cli["main"](compare_args(checkpoints, directory, cp3, reported, report_only=True))
    report = json.loads((reported / "report.json").read_text())
    assert list(reported.glob("*.mp4")) == []
    assert not (reported / "clips.json").exists()
    (row,) = report["clips"]
    assert row["bc"] == clip["bc"] and row["robust"] == clip["robust"]
    assert row["save"] == clip["save"]


def test_reproduces_simulate(tmp_path, checkpoints):
    directory = build_cache(tmp_path)
    cp3 = cp3_results(tmp_path)
    bc_path, robust_path, adv_path = checkpoints

    out = tmp_path / "out"
    cli["main"](compare_args(checkpoints, directory, cp3, out, report_only=True))
    (clip,) = json.loads((out / "report.json").read_text())["clips"]

    c = cli["evaluation_config"](CONFIGS)
    scene = cli["load_scenes"]("cache", directory, ["test"], c.data)["test"]
    params = serialization.msgpack_restore(adv_path.read_bytes())
    planners = (
        bc.planner(bc.load(bc_path)),
        bc.planner(robust.load(robust_path)),
    )
    for side, planner in zip(("bc", "robust"), planners, strict=True):
        data = simulate(params, scene, c, planner, False, seed=0, full=True)[0]
        expected = scenario_row(data, "test")
        for key in ("collided", "first_collision_step", "adversary_index"):
            assert clip[side][key] == expected[key]


def test_argument_errors(tmp_path, checkpoints):
    directory = build_cache(tmp_path)
    cp3 = cp3_results(tmp_path)
    valid = compare_args(checkpoints, directory, cp3, tmp_path / "unused")

    # An id outside the --group-ids list is rejected before any rollout.
    group_ids = tmp_path / "group.json"
    group_ids.write_text(json.dumps(["other"]))
    with pytest.raises(ValueError, match="outside group"):
        cli["main"](valid + ["--group-ids", str(group_ids)])

    # --compare requires --ids, --robust-checkpoint and --adversary-checkpoint.
    for missing in (
        ["--compare", "bc-robust", "--robust-checkpoint", "r", "--adversary-checkpoint", "a"],
        ["--compare", "bc-robust", "--ids", "test", "--adversary-checkpoint", "a"],
        ["--compare", "bc-robust", "--ids", "test", "--robust-checkpoint", "r"],
    ):
        with pytest.raises(SystemExit):
            cli["main"](missing)

    # --report-only only makes sense alongside --compare.
    with pytest.raises(SystemExit):
        cli["main"](["--report-only"])
