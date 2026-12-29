"""Check local GPU execution with a single test fixture."""

import time

import jax


def main():
    print("Devices", jax.devices())
    backend = jax.default_backend()
    print("Backend", backend)
    if backend not in ("gpu", "cuda"):
        raise SystemExit("GPU smoke check requires a JAX GPU/CUDA backend")

    from crashhunter.env.rollout import rollout
    from crashhunter.eval.metrics import compute_metrics
    from crashhunter.fixtures.synthetic_scenes import make_scene

    state = jax.block_until_ready(make_scene("straight"))
    start = time.perf_counter()
    final = jax.block_until_ready(rollout(state))
    print(f"Fixture rollout including compilation took {time.perf_counter() - start:.3f} s")
    flags = compute_metrics(final, int(state.timestep) + 1)
    print("Ego collision", flags["collision"], "off-road", flags["offroad"])


if __name__ == "__main__":
    main()
