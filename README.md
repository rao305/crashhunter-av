# CrashHunter

CrashHunter is a research project for stress-testing driving planners in Waymax with JAX. The goal is to train a PPO adversary to find interactions that cause an ego planner to crash, retrain the planner on those interactions, and evaluate it on held-out scenarios.

## Status

CP0 provides the package skeleton, a closed-loop IDM baseline, metrics, rendering and development infrastructure. CP1 adds the WOMD baseline pipeline. Synthetic scenes exist only as unit-test fixtures. Keep all fixture diagnostics local and exclude them from training, reported results and demos.

## CP1 WOMD baselines

Use an authorized GPU pod with the runtime secret `GOOGLE_APPLICATION_CREDENTIALS_JSON`. From the cloned repository root run

```bash
bash scripts/pod_run_cp1.sh
```

For a Git archive, set `GIT_COMMIT` to the source revision on the pod. Both the evaluation and archive metadata use this override, then local Git HEAD, then null. The [pod runbook](docs/cp1_pod_runbook.md) covers setup, estimates and artifact retrieval. Keep the secret in the pod secret manager. Never put raw WOMD records, caches, credentials, logs or run results in Git.

CP1 selects 10,000 training and 2,000 held-out official validation scenarios from WOMD v1.3.0 uncompressed TFExamples. For each split, NumPy `default_rng` permutes shard indices with the configured seed (17 training, 42 validation). Sort the first `ceil(K / expected_per_shard) + margin` indices, then read in shard and record order until K IDs are collected. If short, continue in the remaining permutation order. Only visited shards are recorded. The defaults assume 487 and 293 records per shard respectively and one spare shard. The first pod run creates `manifests/training.json` and `manifests/validation.json`. Retrieve and commit these ID manifests after that run. Later runs validate counts, uniqueness, shard order and SHA-256 of sorted UTF-8 IDs joined with LF and no trailing LF.

Waymax replays the first 11 frames. WOMD simulation keeps all 128 object slots by default. A smaller cap retains the SDC first, then the nearest valid objects by planar distance to the SDC at frame 10 (zero-based), breaking ties in record order. Fixture scenes are unchanged.

IDM uses Waymax's free-road target of 30 m/s to avoid forcing highway traffic down to urban speeds without reading future speeds. It checks current traffic boxes along the logged ego route every metre for 50 m plus 30 m of headway. Only the detection corridor extends straight past the last waypoint. Waymax StateDynamics applies interpolated poses directly and holds at the route end. Traffic follows the log for both planners.

BC reserves 5% of cached training batches (rounded up) for checkpoint selection. The official validation split stays separate for evaluation. One sweep trains at 1e-4 and 3e-4 with identical initial weights, split and shuffles. `checkpoints/cp1.losses.json` stores both epoch histories and the selected rate and epoch. The lowest validation MSE wins across both runs.

BC uses 10 ego frames, 16 nearby objects and 128 roadgraph points in ego coordinates. It samples logged route geometry every 2 m without future timestamps or speeds. A three-layer 512-unit Flax MLP with LayerNorm, GELU and a linear output predicts acceleration and curvature. At 10 Hz the same Waymax bicycle model generates inverse targets and integrates actions. Targets use fixed scales of 2 m/s² and 0.03 m⁻¹, saved with the weights in `checkpoints/cp1.msgpack`. Training skips pairs with either speed below 1 m/s. Rebuild caches and checkpoints after this change.

`results/cp1_baselines.json` contains hashes, revision, configurations, evaluation seconds and planner steps/s. Each scenario reports executed steps, final frame, valid simulated and logged ego counts, collision and off-road flags, first failure details and progress. Summaries include rates, category counts, mean progress and scenario bootstrap 95% intervals. Progress projects the last jointly valid ego position onto valid logged horizon segments starting at frame 10. Logs shorter than 1 m score 1 with `stationary_log` set. Run `.venv/bin/python scripts/analyze_cp1_results.py [path]` for failure IDs and replay intersections. Add `--all` for every ID.

## Repository layout

- `src/crashhunter/env/` and `planners/` implement simulation and ego control.
- `adversary/` and `train/` reserve space for policy learning.
- `eval/` and `viz/` compute metrics and render simulated trajectories.
- `fixtures/` builds test inputs. `utils/` handles runtime setup.
- `src/crashhunter/config.py` defines checkpoint defaults.
- `scripts/` contains credential checks, GPU smoke testing and local fixture debugging.
- `tests/` covers simulation, metrics, rendering and infrastructure.

## Setup

Use Python 3.11 and uv. The project pins Waymax to a Git revision in `pyproject.toml`. CI uses the frozen `uv.lock` file.

```sh
uv sync --extra dev
uv run pre-commit install
uv run ruff check .
uv run ruff format --check .
uv run python scripts/check_credentials.py
JAX_PLATFORMS=cpu uv run pytest
```

MP4 rendering requires ffmpeg. The optional GPU smoke check requires a CUDA-enabled JAX installation.

## Waymo credentials at runtime

CPU tests require no credentials. For pod jobs, inject `GOOGLE_APPLICATION_CREDENTIALS_JSON` through the runtime secret manager. Call `setup_credentials()` from `crashhunter.utils.gcp_credentials` before initializing clients. It validates JSON, writes a temporary file with mode `0600`, sets `GOOGLE_APPLICATION_CREDENTIALS` and returns the path. When the source variable is unset, it checks PID 1's NUL-separated environment at `/proc/1/environ`. If neither source is available it leaves the environment unchanged. Call `cleanup_credentials(path)` in a `finally` block.

Never commit credentials. The local pre-commit hook checks filenames and JSON content. Run `uv run python scripts/check_credentials.py` to scan tracked and non-ignored untracked files.

## License

CrashHunter code is released under the [MIT License](LICENSE). Waymax is installed as a dependency under the [Waymax License Agreement for Non-Commercial Use](https://github.com/waymo-research/waymax/blob/main/LICENSE), which restricts use to non-commercial purposes. The Waymo Open Motion Dataset has its own terms.

## Citation

The Waymax license requires citing Waymax.

```bibtex
@inproceedings{waymax,
title={Waymax: An Accelerated, Data-Driven
Simulator for Large-Scale Autonomous Driving Research},
author={Cole Gulino and Justin Fu and Wenjie
Luo and George Tucker and Eli Bronstein and Yiren Lu and Jean Harb and Xinlei Pan and Yan Wang and Xiangyu Chen and John
D. Co-Reyes and Rishabh Agarwal and Rebecca Roelofs and Yao Lu and Nico Montali and Paul Mougin and Zoey Yang and
Brandyn White and Aleksandra Faust, and Rowan McAllister and Dragomir Anguelov and Benjamin Sapp},
booktitle={Proceedings of the Neural Information Processing Systems Track on Datasets and
Benchmarks},year={2023}}
```
