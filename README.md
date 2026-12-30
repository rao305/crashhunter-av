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

IDM is a kinematics-free reference baseline. Waymax StateDynamics moves pose-to-pose without bicycle limits. CP2 attacks BC and CP3 hardens the planner under Waymax InvertibleBicycleModel. The CP1 BC acceptance targets are off-road ≤ 10% and collision ≤ 15% on the same 2,000 validation scenarios.

IDM uses Waymax's free-road target of 30 m/s to avoid forcing highway traffic down to urban speeds without reading future speeds. It checks current traffic boxes along the logged ego route every metre for 50 m plus 30 m of headway. Only the detection corridor extends straight past the last waypoint. Waymax StateDynamics applies interpolated poses directly and holds at the route end. Traffic follows the log for both planners.

BC reserves 5% of cached training batches (rounded up) for checkpoint selection. The official validation split stays separate for evaluation. One sweep trains at 1e-4 and 3e-4 with identical initial weights, split and shuffles. `checkpoints/cp1.losses.json` stores both epoch histories and the selected rate and epoch. Each rate uses cosine decay over 40 configurable epochs. The lowest clean held-out waypoint ADE wins across both runs.

BC replans at 10 Hz. A three-layer 512-unit LayerNorm/GELU MLP predicts ten ego-frame (forward, left) waypoints in metres at 0.2 s intervals through 2 s. Training uses masked coordinate Huber loss (1 m transition), averaged over valid points per sample. Samples below 1 m/s retain weight 0.25. The pure pursuit tracker interpolates at 0.8 s of travel clipped to 3–15 m and uses twice the lateral offset divided by squared chord length (3 m floor). Speed P-control with gain 2 targets path length through 1 s in m/s and brakes to rest below a target of 0.2 m/s. Controls are clipped to ±6 m/s² and ±0.3 m⁻¹.

Features include ten ego frames, 16 neighbours and 128 map points. Divide positions by 30 m, velocities by 15 m/s (relative for neighbours), dimensions by 5 m and map type IDs by 20. Relative heading cosine and sine, rotated map directions and validity flags are unscaled. Sixteen spatial route points every 2 m and the logged position 3 s ahead (last valid frame up to that time) provide privileged route and goal conditioning like Waymax route conditioning. The timed goal conveys information about future pace.

Seeded DART augmentation adds one perturbed copy per clean sample by default. The ego history rotates and scales about the current centre with matching velocities and shifts laterally. Lateral and heading noise are Gaussian with standard deviations 0.5 m and 0.05 rad. Speed changes uniformly by up to ±10%. Recomputed features and unchanged logged future positions in the displaced frame teach immediate correction. Set `CP1PlannerConfig.dart_fraction` from 0 to 0.5 for the expected noisy share. Clean and noisy copies stay in the same split.

Rebuild the float16 cache and checkpoint together. The checkpoint records feature version, network widths, waypoint timing and tracker settings. With existing manifests, budget 20–25 minutes including 540–600 s for cache, 470–600 s for training and 110–180 s for evaluation. See the runbook for assumptions.

Each planner has per-scenario and summary `drift` at `1s`, `2s` and `4s` after frame 10 for jointly valid frames. `position_m` is Euclidean error and `lateral_m` is signed along logged ego left. `planners.bc.open_loop` pools logged-state predictions across validation steps. `ade_m` averages available valid points per prediction, `fde_m` requires the 2 s endpoint, and `accel_mae_m_s2` and `curvature_mae_per_m` measure absolute first-command errors against valid Waymax inverse controls. Summaries include n, mean, p25, median, p75 and p90. The offline analyzer prints drift and quartiles for first failure frames and maximum off-road distances when available.

`results/cp1_baselines.json` contains hashes, revision, configurations, evaluation seconds and planner steps/s. Each scenario reports executed steps, final frame, valid simulated and logged ego counts, collision and off-road flags, first failure details and progress. Summaries include rates, category counts, mean progress and scenario bootstrap 95% intervals. Progress projects the last jointly valid ego position onto valid logged horizon segments starting at frame 10. Logs shorter than 1 m score 1 with `stationary_log` set. Run `.venv/bin/python scripts/analyze_cp1_results.py [path]` for failure IDs and replay intersections. Add `--all` for every ID.

## Repository layout

- `src/crashhunter/env/` and `planners/` implement simulation and ego control.
- `adversary/` and `train/` implement adversary control, rewards and PPO.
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

## CP2 WOMD adversary

CP2 uses proximal policy optimization (PPO) to control one vehicle with Waymax bicycle dynamics. The remaining non-ego traffic follows the log.

At reset, selection considers valid non-ego vehicles within the configured radius. It prefers the nearest vehicle in an adjacent lane strip. Absolute lateral offset in the ego frame determines strip membership. It falls back to the nearest vehicle inside the radius, then the nearest anywhere. Euclidean distance ties go to the lower object index. Exact bounds are in `adversary/selection.py`.

Fault requires overlapping ego and adversary boxes. A trailing adversary is at fault when the midpoint of their overlapping longitudinal projections lies on the ego’s rear half. A mostly side-by-side overlap also counts when the ego follows its logged path in lateral position and heading. See `adversary/rewards.py` for tolerances. Fault cancels the collision bonus and incurs a penalty. Ego off-road events earn a bonus. Adversary off-road events, infeasible motion and excess distance from its logged polyline incur penalties.

The Gaussian actor starts with a neutral mean and learns both longitudinal and lateral acceleration. It holds normalized commands for a configurable decision interval. Each frame converts lateral acceleration to curvature at the current speed and applies the environment’s physical limits. A small shaping reward tracks changes in proximity to front bumper contact in the ego frame. Moving away reverses that reward. The fixture sanity check samples distinct jittered scenes from a local pool at each rollout reset. It compares the learned mean policy with its initialization and log replay on held-out fixtures.

The `passing` fixture starts the adjacent car 1 m behind at reset, traveling at 19 m/s against the ego’s 2 m/s before jitter. Five seconds allow it to pass, merge with a gap and brake. The fixture IDM accelerates toward 15 m/s and reacts late by design (1 m lookahead, zero target spacing and time headway, 20 m/s² comfortable deceleration). This makes a rear impact possible after the passing car establishes a lead. The original `straight` scene favors a short-gap merge that the fault rule penalizes.

Run the fixture sanity check with `JAX_PLATFORMS=cpu .venv/bin/python scripts/train_adversary.py --scene passing`. Use `--help` for budget and seed options. The default prints diagnostics only. Add `--save` to keep parameters and a local summary under `runs/cp2/`. These files are for testing only.

### GPU pod run

Follow the [CP2 runbook](docs/cp2_pod_runbook.md) to upload the CP1 BC checkpoint and launch `bash scripts/pod_run_cp2.sh`. The default target uses CP1 features, waypoint prediction, tracking and bicycle dynamics at every frame. Set `CP2_EGO=idm` for the secondary StateDynamics target.

Before terminating the pod, [render and retrieve side-by-side CP2 clips](docs/cp2_pod_runbook.md#clips).

CP2 verifies the committed CP1 manifests and filters the selected vehicle once per scenario at frame 10. The logged ego must be valid. The selected valid non-SDC vehicle must be within 30 m, valid through frame 90 and moving at least 1 m/s at frame 10 or on average over frames 11–90. Each split index records qualifying counts and the first rejection reason. The compressed cache retains every CP1 object, frame and map point.

Tune two learning rates on training candidates, reserving a fixed 5% for collision rate minus realism-penalty rate. Retrain from scratch on all training candidates. Compare deterministic attacks with log replay on the same qualifying validation scenes. The archive contains paired results, checkpoints and a mining bank of collisions unique to the trained condition. The pod remains up for retrieval. Verify the downloaded checksum before manual termination.

## CP3 robust planner

Follow the [A5000 runbook](docs/cp3_pod_runbook.md) for the private inputs and guarded launch. CP3 fine-tunes the CP1 waypoint mean with PPO and a Gaussian KL penalty toward frozen BC. Training mixes logged traffic, live CP2 attacks and filtered bank replay. A second PPO run adapts the CP2 adversary to the deterministic robust planner.

`results/cp3_robust.json` compares BC and robust on matched normal, frozen-adversary and retrained-adversary scenarios. Every held-out comparison excludes all training bank IDs. Inspect `seen_bank` separately. Each attack mode reports a `primary` not-at-fault ego collision rate (count, n, rate and bootstrap 95% interval) for BC and robust, plus the paired robust-minus-BC difference with a paired bootstrap 95% interval. `done_criteria` declares robust beating BC in a mode when the upper bound of that paired difference interval is below zero, and an overall pass when it beats BC in both attack modes and the held-out normal tolerance check passes. Normal collision and off-road rates may each increase by at most one percentage point and mean progress may fall by at most 0.02.
