"""Shared 10 Hz motion diagnostics for simulation, cache and mined tracks."""

import jax.numpy as jnp

from crashhunter.adversary.selection import local

MAX_ACCEL = 3.0
MAX_BRAKING = 6.0
MAX_LATERAL = 5.0


def clip_action(action, speed):
    """No reversing, and lateral acceleration limited at both ends of a step."""
    action = jnp.asarray(action)
    a = jnp.clip(action[..., 0], jnp.maximum(-MAX_BRAKING, -10 * speed), MAX_ACCEL)
    limit = jnp.minimum(0.3, MAX_LATERAL / jnp.maximum(1.0, speed + 0.1 * jnp.maximum(a, 0)) ** 2)
    return jnp.stack([a, jnp.clip(action[..., 1], -limit, limit)], axis=-1)


def signals(speed, yaw, valid, c):
    """Absolute per-transition values. NaN marks missing or gated samples."""
    ok = valid[..., 1:] & valid[..., :-1]
    acc = jnp.where(ok, jnp.diff(speed) * 10, jnp.nan)
    jerk = jnp.diff(acc, prepend=jnp.full_like(acc[..., :1], jnp.nan)) * 10
    moving = ok & (jnp.minimum(speed[..., 1:], speed[..., :-1]) >= c.min_speed_mps)
    mean = (speed[..., 1:] + speed[..., :-1]) / 2
    dy = jnp.diff(yaw)
    omega = jnp.where(moving, 10 * jnp.arctan2(jnp.sin(dy), jnp.cos(dy)), jnp.nan)
    return dict(
        accel=abs(acc),
        jerk=abs(jerk),
        lateral_accel=abs(omega * mean),
        curvature=abs(omega) / jnp.maximum(mean, 1e-6),
    )


def infeasible(speed, yaw, valid, c, action=None):
    """One track ending now. Require persistence in the same signal.

    A gross speed discontinuity (> 4 times the acceleration limit) or
    an out-of-envelope applied control is an immediate hard failure.
    """
    values = signals(speed, yaw, valid, c)
    limits = dict(
        accel=c.max_accel_mps2,
        jerk=c.max_jerk_mps3,
        lateral_accel=c.max_lateral_mps2,
        curvature=c.max_curvature_inv_m,
    )
    fail = values["accel"][-1] > 4 * c.max_accel_mps2
    if action is not None:
        fail |= (
            valid[-2] & valid[-1] & ~jnp.all(abs(action - clip_action(action, speed[-2])) <= 1e-5)
        )
    if speed.size > c.persistence_steps:
        for key, limit in limits.items():
            fail |= (values[key][-c.persistence_steps :] > limit + 1e-5).all()
    return fail


def fault(x, y, ego_lateral, adv_lateral, ego_speed, valid):
    """Pair contact, last 1.5 s ending now, approximate 4.8 x 2 m vehicles.

    Rear impact behind the ego or dominant inward sideswipe. For a front
    impact require an inward crossing of the 2 m corridor with <1 s net
    headway. An established lead or an ego-led merge doesn't qualify.
    Lateral velocities use a common recent ego axis, not each car's own yaw.
    """
    side = jnp.sign(y[:-1])
    inward = -side * adv_lateral[1:]
    dominates = (inward > 0.3) & (inward > side * ego_lateral[1:]) & (abs(y[1:]) < abs(y[:-1]))
    contiguous = jnp.cumprod(valid[::-1])[::-1].astype(bool)
    crossing = (abs(y[:-1]) > 2) & (abs(y[1:]) <= 2)
    short = (x[1:] > 0) & (x[1:] - 4.8 < ego_speed[1:])
    cut = (contiguous[:-1] & crossing & dominates & short).any() & (x[-1] > 0)
    swipe = (abs(x[-1]) < 3.6) & (abs(y[-1]) > 1) & dominates[-1] & valid[-2]
    rear = (x[-1] <= -3.6) & (abs(y[-1]) <= 2)
    return valid[-1] & (rear | swipe | cut)


def track_fault(delta, yaw, ego_vel, adv_vel, valid, t, start):
    """Use a 300 ms lagged ego heading to retain ego steering in lateral speeds."""
    ids = t + jnp.arange(-15, 1)
    k = jnp.maximum(ids, start)
    axis = yaw[jnp.maximum(k - 3, start)]
    xy = local(delta[k], yaw[k])
    return fault(
        xy[:, 0],
        xy[:, 1],
        local(ego_vel[k], axis)[:, 1],
        local(adv_vel[k], axis)[:, 1],
        jnp.linalg.norm(ego_vel[k], axis=-1),
        valid[k] & (ids >= start),
    )
