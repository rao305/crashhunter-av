# CrashHunter

CrashHunter is a research project for stress-testing driving planners in Waymax with JAX. The goal is to train a PPO adversary to find interactions that cause an ego planner to crash, retrain the planner on those interactions, and evaluate it on held-out scenarios.

## Status

CP0 provides the package skeleton, a closed-loop IDM baseline, metrics, rendering and development infrastructure. Real data access is pending license registration. Synthetic scenes exist only as unit-test fixtures. Keep all fixture diagnostics local and exclude them from training, reported results and demos.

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

CP0 tests require no credentials. For future pod jobs, inject `GOOGLE_APPLICATION_CREDENTIALS_JSON` through the runtime secret manager. Call `setup_credentials()` from `crashhunter.utils.gcp_credentials` before initializing clients. It validates JSON, writes a temporary file with mode `0600`, sets `GOOGLE_APPLICATION_CREDENTIALS` and returns the path. It leaves the environment unchanged when the source variable is absent. Call `cleanup_credentials(path)` in a `finally` block.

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
