import json

import jax.numpy as jnp
import pytest
from waymax import datatypes as dt

from crashhunter.eval.metrics import compute_metrics, write_metrics_json


@pytest.fixture(scope="module")
def minimal():
    # Two stationary boxes on a short strip bounded at y = +/- 3.
    ones = jnp.ones((2, 2))
    log = dt.Trajectory.zeros((2, 2)).replace(
        x=jnp.array([[0.0, 0.0], [8.0, 8.0]]),
        length=ones * 4,
        width=ones * 2,
        height=ones * 1.5,
        valid=ones.astype(bool),
    )
    ego = jnp.array([True, False])
    ids = jnp.arange(2)
    meta = dt.ObjectMetadata(
        ids=ids,
        object_types=ids * 0 + 1,
        is_sdc=ego,
        is_valid=ids >= 0,
        is_modeled=ego,
        is_controlled=ego,
        objects_of_interest=ego,
    )
    x = jnp.arange(-5.0, 12.0)
    rx = jnp.concatenate((x, x[::-1]))
    dx = jnp.repeat(jnp.array([1.0, -1.0]), len(x))
    road = dt.RoadgraphPoints(
        x=rx,
        y=-3 * dx,
        z=rx * 0,
        dir_x=dx,
        dir_y=rx * 0,
        dir_z=rx * 0,
        types=jnp.full(rx.shape, 15),
        ids=(dx < 0).astype(int),
        valid=dx != 0,
    )
    p = x[None, :]
    paths = dt.Paths(
        x=p,
        y=p * 0,
        z=p * 0,
        arc_length=p + 5,
        valid=p >= -5,
        ids=jnp.zeros_like(p, int),
        on_route=jnp.array([[True]]),
    )
    z = jnp.zeros((1, 2))
    lights = dt.TrafficLights(
        x=z, y=z, z=z, state=z.astype(int), lane_ids=z.astype(int), valid=z.astype(bool)
    )
    return dt.SimulatorState(
        sim_trajectory=log,
        log_trajectory=log,
        object_metadata=meta,
        roadgraph_points=road,
        sdc_paths=paths,
        log_traffic_light=lights,
        timestep=jnp.array(1),
    )


def test_clean(minimal, tmp_path):
    result = compute_metrics(minimal)
    assert result["collision"] is False
    assert result["offroad"] is False
    assert result["log_divergence"] == 0
    path = tmp_path / "metrics.json"
    write_metrics_json(path, result)
    assert json.loads(path.read_text()) == result


def test_overlap(minimal):
    traj = minimal.sim_trajectory
    hit = traj.replace(x=traj.x.at[1, 0].set(0))
    assert compute_metrics(minimal.replace(sim_trajectory=hit))["collision"] is True


def test_outside(minimal):
    traj = minimal.sim_trajectory
    outside = traj.replace(y=traj.y.at[0, 1].set(7))
    result = compute_metrics(minimal.replace(sim_trajectory=outside))
    assert result["offroad"] is True
    assert result["log_divergence"] == pytest.approx(3.5)


def test_impossible_acceleration(minimal):
    traj = minimal.sim_trajectory
    jump = traj.replace(vel_x=traj.vel_x.at[0, 1].set(20.0))
    result = compute_metrics(minimal.replace(sim_trajectory=jump))
    assert result["kinematic_infeasibility"] is True
    assert result["kinematic_infeasibility_rate"] == 1.0
