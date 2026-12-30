# CP1 pod runbook

## Launch

Run the WOMD pipeline only on the pod. The development box never runs these stages. Local tests use synthetic records in temporary directories.

Use a fresh Ubuntu RunPod PyTorch image with CUDA 12 compatible drivers, an RTX A6000 (48 GB), 8 vCPUs, 32 GB host RAM and 60 GB container disk. Use ephemeral storage under `/workspace`. No network volume is needed. Allow outbound access to dependency hosts and GCS. Confirm WOMD access for the authorized account before provisioning.

Inject `GOOGLE_APPLICATION_CREDENTIALS_JSON` as a RunPod secret. Never paste its value into a shell, argument, repository file or log. Leave shell tracing disabled. If the shell lacks the source variable, the helper reads PID 1's environment at `/proc/1/environ`. Preflight prints only true or false for presence. If the file is inaccessible and the variable is absent, preflight stops. Each Python stage creates a private temporary credential file in its own process and removes it on exit through a finally block. The smoke test runs before the credential setup and data stages.

From the cloned repository root run

```bash
bash scripts/pod_run_cp1.sh
```

When deploying a Git archive, pass `GIT_COMMIT=<source-sha>` before the launch command, replacing the placeholder with the revision used to build the archive. Evaluation `meta.git_commit` and run info `git_commit` use the override, then `git rev-parse HEAD`, then null.

The launcher requires Python 3, Git, curl and standard Ubuntu shell tools. It installs uv if missing, syncs the frozen Python 3.11 environment, adds CUDA 12 support for the locked JAX version and uses the locked TensorFlow wheel's built-in GCS support. It stops on failure. Inspect `logs/pod_cp1_<timestamp>.log` for the last stage. The credentials stage checks secret presence, JSON syntax and filesystem registration. It checks the first shard of each split with `tf.io.gfile.exists`, logging only the shard path and boolean result. A failed check stops the run before manifest generation.

The default root is `gs://waymo_open_dataset_motion_v_1_3_0`. Set `WOMD_ROOT` to override it, or provide complete `WOMD_TRAINING_PATH` and `WOMD_VALIDATION_PATH` patterns ending in `@1000` and `@150`. Use plain paths without embedded credentials. For example, training uses `uncompressed/tf_example/training/training_tfexample.tfrecord@1000` below the root. The subset rule is in the [README](../README.md). A mismatched manifest stops the run. Check configuration and provenance before replacing it.

## Planning estimates

Budget **20–25 minutes** (1,193–1,453 s) with existing manifests, excluding provisioning. These are projections for a 4090 at comparable throughput using the A5000 run 2 timing of 564 s as a reference. No GPU speedup assumed.

| Stage | Run 2 seconds | Projected seconds |
| --- | ---: | ---: |
| Install | 28 | 28 |
| Smoke | 28 | 28 |
| Credentials | 9 | 9 |
| Manifests | 7 | 7 |
| Cache | 268 | 540–600 |
| BC sweep | 146 | 470–600 |
| Evaluation | 76 | 110–180 |
| Pack | 1 | 1 |

Stage times are rounded independently. Cache extraction roughly doubles with DART plus waypoint labels, with one streaming pass. For the same two rates, 146 × (40/25) × (1.52M/760k) ≈ 467 s before allowance for the larger head and masked loss. Even twice the upper training estimate fits within an hour. Evaluation adds logged-state feature extraction, inference and drift diagnostics. Allow roughly six extra minutes for manifest regeneration.

Manifest generation reads the chosen shards once for IDs (12–24 GB). Cache construction reads the selected training shards again (10–21 GB), and evaluation rereads the validation shards (about 2–4 GB). Budget roughly 24–49 GB of streaming on a first run. The last shard of each split may be read only in part during manifest generation.

Preflight requires 30 GiB free. Reserve 15–25 GiB for environment, downloads and build caches. The float16 cache needs up to 1,600,000 × 1,067 × 2 bytes (about 3.18 GiB for 1,036 inputs, 20 coordinates, ten masks and one weight) plus headers. Training briefly uses up to 6.4 GiB of host RAM for arrays to combine shards. Allow several GiB for temporary files and logs. TFRecords stream directly. The cache defaults to `/workspace/cache/cp1` and can be moved with `CP1_CACHE`.

## Check the rerun

Use both reviewed manifests in `manifests/`. Rebuild the cache and checkpoint together. Old targets and weights use different units. Each learning rate (1e-4 and 3e-4) gets 40 configurable epochs with cosine decay with the same seed, shuffled training order and held-out 5% of cache batches. Compare `runs[].epochs` and `selected` in the losses file. Selection minimizes clean held-out waypoint ADE over all epochs and rates. The archive includes the winning checkpoint and both histories.

IDM is a kinematics-free reference baseline. Waymax StateDynamics moves pose-to-pose without bicycle limits. CP2 and CP3 will attack and harden BC/PPO under Waymax InvertibleBicycleModel. The CP1 BC acceptance targets are off-road ≤ 10% and collision ≤ 15% on the same 2,000 validation scenarios.

BC replans at 10 Hz. A three-layer 512-unit LayerNorm/GELU MLP predicts ten ego-frame (forward, left) waypoints in metres at 0.2 s intervals through 2 s. Training uses masked coordinate Huber loss (1 m transition), averaged over valid points per sample. Samples below 1 m/s retain weight 0.25. The pure pursuit tracker interpolates at 0.8 s of travel clipped to 3–15 m and uses twice the lateral offset divided by squared chord length (3 m floor). Speed P-control with gain 2 targets path length through 1 s in m/s and brakes to rest below a target of 0.2 m/s. Controls are clipped to ±6 m/s² and ±0.3 m⁻¹.

Features include ten ego frames, 16 neighbours and 128 map points. Divide positions by 30 m, velocities by 15 m/s (relative for neighbours), dimensions by 5 m and map type IDs by 20. Relative heading cosine and sine, rotated map directions and validity flags are unscaled. Sixteen spatial route points every 2 m and the logged position 3 s ahead (last valid frame up to that time) provide privileged route and goal conditioning like Waymax route conditioning. The timed goal conveys information about future pace.

Seeded DART augmentation adds one perturbed copy per clean sample by default. The ego history rotates and scales about the current centre with matching velocities and shifts laterally. Lateral and heading noise are Gaussian with standard deviations 0.5 m and 0.05 rad. Speed changes uniformly by up to ±10%. Recomputed features and unchanged logged future positions in the displaced frame teach immediate correction. Set `CP1PlannerConfig.dart_fraction` from 0 to 0.5 for the expected noisy share. Clean and noisy copies stay in the same split.

Each planner has per-scenario and summary `drift` at `1s`, `2s` and `4s` after frame 10 for jointly valid frames. `position_m` is Euclidean error and `lateral_m` is signed along logged ego left. `planners.bc.open_loop` pools logged-state predictions across validation steps. `ade_m` averages available valid points per prediction, `fde_m` requires the 2 s endpoint, and `accel_mae_m_s2` and `curvature_mae_per_m` measure absolute first-command errors against valid Waymax inverse controls. Summaries include n, mean, p25, median, p75 and p90. The offline analyzer prints drift and quartiles for first failure frames and maximum off-road distances when available.

IDM uses the Waymax free-road target of 30 m/s, 2 s time headway, 2 m spacing, 2 m/s² acceleration and 4 m/s² comfortable deceleration. The ego-only implementation checks the first occupied metre along 50 m of logged route plus 30 m extra, extending along the last tangent if needed. It checks current boxes and cannot anticipate a future cut-in. StateDynamics follows the interpolated route and stops at its end, which can produce abrupt stops. Inspect `meta.configs.idm` for settings.

Check `meta.eval_wall_seconds` and `meta.steps_per_second` (all three planners combined, including streaming, compilation and summary work). Every row must have `steps_executed` 80 and zero-based `final_timestep` 90. Compare `valid_ego_steps` with `valid_log_ego_steps`. Progress excludes invalid logged segments and invalid tails. Below 1 m logged arc length, `stationary_log` is true and progress is 1.

- `collision_detail` gives first timestep, ego speed and all overlapping objects with ID, type, speed and category. The first object slot determines the scenario category. `collision_categories` counts each category over all scenarios with bootstrap intervals. These labels are geometric heuristics. Side takes priority for lateral centre offsets of at least half the ego width. Front and rear require overlap with that half of the ego and longitudinal centre offset of at least one quarter ego length. Rear strikes additionally require positive forward velocity and over 0.1 m/s closing speed in ego axes. Remaining cases are other.
- `offroad_detail` gives first timestep, speed, simulated and logged validity there and maximum signed corner distance in metres across valid simulated horizon frames. Positive means outside.
- Run `.venv/bin/python scripts/analyze_cp1_results.py results/cp1_baselines.json --all` offline. Old files group collisions as unattributed. Without `--all` it prints five IDs per group. Cross-tabs match scenario IDs across planners.

## Recovery and retrieval

Rerunning the command verifies existing manifests and rebuilds the cache. For an isolated retry on the same configured pod, use `.venv/bin/python -m crashhunter.pipelines.cp1` with one of `credentials`, `manifests`, `cache`, `train` or `eval`. Keep the same environment and inputs for dependent stages. Standalone evaluation also accepts `.venv/bin/python -m crashhunter.eval.baselines --checkpoint checkpoints/cp1.msgpack --output results/cp1_baselines.json`.

Before terminating the pod, download `/workspace/crashhunter_cp1_artifacts.tar.gz` (override with `OUT_TARBALL`) through the pod file browser or use the SSH endpoint from RunPod on the receiving machine.

```bash
scp -P "$POD_PORT" "root@$POD_HOST:/workspace/crashhunter_cp1_artifacts.tar.gz" .
sha256sum crashhunter_cp1_artifacts.tar.gz
tar -tzf crashhunter_cp1_artifacts.tar.gz
```

Compare the digest with the launcher's final SHA-256. Verify the results JSON, best-validation BC msgpack, per-epoch train Huber loss and validation ADE in `checkpoints/cp1.losses.json`, current log, both manifests and `run_info.json` with Git revision, package freeze, GPU information and timings. Archive timing covers packing through the metadata snapshot. The terminal shows final elapsed time and checksum. Keep artifacts private and copy only the two reviewed manifest JSON files back into the repository for the first manifest commit. Terminating the pod destroys local files.
