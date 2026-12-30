"""TEST FIXTURES ONLY. Never use these scenes for reported results, training or demos."""

import jax
import jax.numpy as jnp
import numpy as np
from waymax import datatypes as dt

# Initial x, y, speed and heading for the two surrounding vehicles.
SCENES = {
    "straight": [(32, 0, 10, 0), (-8, 4, 11, 0)],
    # At reset (t=1 s) the faster neighbor is still 1 m behind the ego.
    "passing": [(32, 0, 10, 0), (-18, 4, 19, 0)],
    "merge": [(38, 0, 10, 0), (-20, -6, 10, 0)],
    "intersection": [(34, 0, 10, 0), (45, -26, 10, np.pi / 2)],
}
STEPS = 91
WARMUP = 11


def _ramp(x):
    u = np.clip(x / 50, 0, 1)
    return -6 * (1 - u * u * (3 - 2 * u))


def _road(name):
    curves = []
    lane = dt.MapElementIds.LANE_SURFACE_STREET
    edge = dt.MapElementIds.ROAD_EDGE_BOUNDARY

    def add(x, y, kind=lane):
        x, y = np.broadcast_arrays(x, y)
        dx, dy = np.gradient(x), np.gradient(y)
        norm = np.hypot(dx, dy)
        curves.append(
            np.column_stack(
                (x, y, dx / norm, dy / norm, np.full_like(x, kind), np.full_like(x, len(curves)))
            )
        )

    x = np.arange(-50.0, 161.0)
    add(x, 0)
    if name == "intersection":
        add(45, x)
        for part in (x[x <= 42], x[x >= 48]):
            add(part, -3, edge)
            add(part[::-1], 3, edge)
            vertical = part[np.abs(part - 45) > 3] - 45
            add(48, vertical, edge)
            add(42, vertical[::-1], edge)
    else:
        if name == "merge":
            add(x[x <= 50], _ramp(x[x <= 50]))
            add(x, _ramp(x) - 2, edge)
            add(x[::-1], 2, edge)
        else:
            add(x, 4)
            add(x, -2, edge)
            add(x[::-1], 6, edge)
    points = np.concatenate(curves)
    size = 1280
    px, py, dx, dy, types, ids = jnp.asarray(
        np.pad(points, ((0, size - len(points)), (0, 0))), dtype=jnp.float32
    ).T
    z = jnp.zeros_like(px)
    return dt.RoadgraphPoints(
        x=px,
        y=py,
        z=z,
        dir_x=dx,
        dir_y=dy,
        dir_z=z,
        types=types.astype(jnp.int32),
        ids=ids.astype(jnp.int32),
        valid=jnp.arange(size) < len(points),
    )


def make_scene(name: str, seed: int = 0, jitter: float = 0.0) -> dt.SimulatorState:
    """Return an unbatched scene after eleven logged frames. Jitter is in m and m/s."""
    if not 0 <= jitter <= 0.5:
        raise ValueError("jitter must be between 0 and 0.5")
    rng = np.random.default_rng(seed)
    t = np.arange(STEPS) * 0.1
    tracks = []
    ego_speed = 2 if name == "passing" else 10
    for i, (x0, y0, v, angle) in enumerate([(0, 0, ego_speed, 0), *SCENES[name]]):
        offset, dv = rng.uniform(-jitter, jitter, 2)
        distance = offset + (v + dv) * t
        if name == "passing" and i == 0:
            # Keep the warmup at 2 m/s, then extend the route at up to 14 m/s.
            elapsed = np.maximum(t - 1.1, 0)
            distance += 2 * (elapsed**2 - np.maximum(elapsed - 3, 0) ** 2)
        x = x0 + distance * np.cos(angle)
        y = _ramp(x) if name == "merge" and i == 2 else y0 + distance * np.sin(angle)
        tracks.append((x, y))
    x, y = np.asarray(tracks, dtype=np.float32).transpose(1, 0, 2)
    vx, vy = np.gradient(x, 0.1, axis=1), np.gradient(y, 0.1, axis=1)
    n = len(tracks)
    ones = jnp.ones(x.shape)
    log = dt.Trajectory(
        x=jnp.asarray(x),
        y=jnp.asarray(y),
        z=ones * 0,
        vel_x=jnp.asarray(vx),
        vel_y=jnp.asarray(vy),
        yaw=jnp.arctan2(vy, vx),
        valid=ones.astype(bool),
        timestamp_micros=jnp.broadcast_to(jnp.arange(STEPS, dtype=jnp.int32) * 100000, x.shape),
        length=ones * 4.5,
        width=ones * 1.8,
        height=ones * 1.5,
    )
    ids = jnp.arange(n, dtype=jnp.int32)
    ego = ids == 0
    meta = dt.ObjectMetadata(
        ids=ids,
        object_types=jnp.full_like(ids, dt.ObjectTypeIds.VEHICLE),
        is_sdc=ego,
        is_valid=ids >= 0,
        is_modeled=ego,
        is_controlled=ego,
        objects_of_interest=ego,
    )
    px = jnp.arange(-50, 161, dtype=jnp.float32)[None, :]
    zero = jnp.zeros_like(px)
    paths = dt.Paths(
        x=px,
        y=zero,
        z=zero,
        ids=zero.astype(jnp.int32),
        valid=px >= -50,
        on_route=jnp.ones((1, 1), bool),
        arc_length=px + 50,
    )
    light = jnp.zeros((1, STEPS))
    lights = dt.TrafficLights(
        x=light,
        y=light,
        z=light,
        state=light.astype(jnp.int32),
        lane_ids=light.astype(jnp.int32),
        valid=light.astype(bool),
    )
    state = dt.SimulatorState(
        sim_trajectory=dt.fill_invalid_trajectory(log),
        log_trajectory=log,
        log_traffic_light=lights,
        object_metadata=meta,
        timestep=jnp.array(-1),
        sdc_paths=paths,
        roadgraph_points=_road(name),
    )
    return dt.update_state_by_log(state, WARMUP)


def batch_scenes(*states):
    return jax.tree.map(lambda *xs: jnp.stack(xs), *states)
