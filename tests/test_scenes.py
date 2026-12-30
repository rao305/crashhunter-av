import jax
import jax.numpy as jnp
import numpy as np
import pytest
from waymax import metrics

from crashhunter.env.rollout import rollout
from crashhunter.eval.metrics import compute_metrics
from crashhunter.fixtures.synthetic_scenes import SCENES, batch_scenes, make_scene
from crashhunter.planners.idm import make_idm_planner
from crashhunter.viz.render import render_mp4


@pytest.fixture(scope="module", params=SCENES)
def scene(request):
    return make_scene(request.param)


@jax.jit
def _log_collisions(state):
    return jax.lax.map(
        lambda t: metrics.OverlapMetric().compute(state.replace(timestep=t)).value, jnp.arange(91)
    )


def test_log(scene):
    scene.validate()
    for component in (
        scene.log_trajectory,
        scene.sim_trajectory,
        scene.object_metadata,
        scene.log_traffic_light,
        scene.sdc_paths,
        scene.roadgraph_points,
    ):
        component.validate()
    assert scene.log_trajectory.shape == (3, 91)
    assert scene.timestep == 10
    assert scene.sim_trajectory.valid[:, :11].all()
    assert not scene.sim_trajectory.valid[:, 11:].any()
    assert scene.object_metadata.is_sdc.sum() == 1
    assert scene.sdc_paths.on_route.any() and scene.sdc_paths.valid.all()
    log = scene.replace(sim_trajectory=scene.log_trajectory, timestep=jnp.array(90))
    assert not _log_collisions(log).any()
    assert not compute_metrics(log)["offroad"]


def test_rollout(scene):
    final = rollout(scene)
    assert final.timestep == 90
    np.testing.assert_allclose(final.sim_trajectory.xy[1:], scene.log_trajectory.xy[1:])
    assert final.sim_trajectory.valid.all()
    result = compute_metrics(final, 11)
    assert not result["collision"]
    assert not result["offroad"]
    assert result["sdc_progression"] > 0
    assert 0 < result["progress_fraction"] <= 1


def test_batch():
    batch = batch_scenes(*(make_scene(name, seed=3, jitter=0.2) for name in SCENES))
    assert batch.shape == (len(SCENES),)
    batch.validate()


def test_render(tmp_path):
    import imageio_ffmpeg

    try:
        imageio_ffmpeg.get_ffmpeg_exe()
    except RuntimeError:
        pytest.skip("ffmpeg missing")
    path = tmp_path / "short.mp4"
    render_mp4(rollout(make_scene("straight"), 2), path, start_step=10)
    assert path.stat().st_size > 0


def test_idm_reacts_to_current_speed():
    scene = make_scene("straight")
    sim = scene.sim_trajectory
    slow = sim.replace(vel_x=sim.vel_x.at[0, 10].set(5.0))
    final = rollout(scene.replace(sim_trajectory=slow), 1)
    assert 5.0 < final.sim_trajectory.vel_x[0, 11] < 6.0


# Cover the initial lead distances (32–38 m) before the ego closes the gap.
_FAST_IDM = make_idm_planner(desired_vel=14.0, lookahead_m=40)


@pytest.mark.parametrize("name", SCENES)
def test_idm_follows_slower_lead(name):
    final = rollout(make_scene(name), planner=_FAST_IDM)
    result = compute_metrics(final, 11)
    assert not result["collision"]
    assert not result["offroad"]
    assert result["log_divergence"] > 0

    if name == "straight":
        frame = final.current_sim_trajectory
        gap = frame.x[1, 0] - frame.x[0, 0] - (frame.length[0, 0] + frame.length[1, 0]) / 2
        assert gap > 0
        assert frame.speed[0, 0] <= frame.speed[1, 0] + 1.0
