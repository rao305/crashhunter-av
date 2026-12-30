"""Require a working CUDA backend before starting the pod pipeline."""

import time

import jax
import jax.numpy as jnp


def main():
    print("Devices", jax.devices())
    gpus = [device for device in jax.devices() if device.platform == "gpu"]
    if jax.default_backend() != "gpu" or not gpus:
        raise SystemExit("GPU smoke check requires a JAX GPU/CUDA backend")
    value = jax.jit(lambda x: (x @ x).mean())(jnp.ones((1024, 1024), device=gpus[0]))
    if value.device != gpus[0] or float(value) != 1024:
        raise SystemExit("GPU matrix product failed")
    print("GPU matrix product passed")

    from crashhunter.env.rollout import rollout
    from crashhunter.eval.metrics import compute_metrics
    from crashhunter.fixtures.synthetic_scenes import make_scene
    from crashhunter.planners.idm import ego_action

    state = jax.block_until_ready(make_scene("straight"))
    start = time.perf_counter()
    final = jax.block_until_ready(rollout(state, planner=ego_action))
    print(f"IDM fixture compile + run took {time.perf_counter() - start:.3f} s")
    flags = compute_metrics(final, int(state.timestep) + 1)
    print("Ego collision", flags["collision"], "off-road", flags["offroad"])


if __name__ == "__main__":
    main()
