# CP1 pod runbook

## Launch

Run the WOMD pipeline only on the pod. The development box never runs these stages. Local tests use synthetic records in temporary directories.

Use a fresh Ubuntu RunPod PyTorch image with CUDA 12 compatible drivers, an RTX A6000 (48 GB), 8 vCPUs, 32 GB host RAM and 60 GB container disk. Use ephemeral storage under `/workspace`. No network volume is needed. Allow outbound access to dependency hosts and GCS. Confirm WOMD access for the authorized account before provisioning.

Inject `GOOGLE_APPLICATION_CREDENTIALS_JSON` as a RunPod secret. Never paste its value into a shell, argument, repository file or log. Leave shell tracing disabled. If the shell lacks the source variable, the helper reads PID 1's environment at `/proc/1/environ`. Preflight prints only true or false for presence. If the file is inaccessible and the variable is absent, preflight stops. Each Python stage creates a private temporary credential file in its own process and removes it on exit through a finally block. The smoke test runs before the credential setup and data stages.

From the cloned repository root run

```bash
bash scripts/pod_run_cp1.sh
```

When deploying a Git archive, pass `GIT_COMMIT=<source-sha>` before the launch command, replacing the placeholder with the revision used to build the archive. Evaluation `git_commit` and run info `git_sha` use the override, then `git rev-parse HEAD`, then null.

The launcher requires Python 3, Git, curl and standard Ubuntu shell tools. It installs uv if missing, syncs the frozen Python 3.11 environment, adds CUDA 12 support for the locked JAX version and uses the locked TensorFlow wheel's built-in GCS support. It stops on failure. Inspect `logs/pod_cp1_<timestamp>.log` for the last stage. The credentials stage checks secret presence, JSON syntax and filesystem registration. It checks the first shard of each split with `tf.io.gfile.exists`, logging only the shard path and boolean result. A failed check stops the run before manifest generation.

The default root is `gs://waymo_open_dataset_motion_v_1_3_0`. Set `WOMD_ROOT` to override it, or provide complete `WOMD_TRAINING_PATH` and `WOMD_VALIDATION_PATH` patterns ending in `@1000` and `@150`. Use plain paths without embedded credentials. For example, training uses `uncompressed/tf_example/training/training_tfexample.tfrecord@1000` below the root. The subset rule is in the [README](../README.md). A mismatched manifest stops the run. Check configuration and provenance before replacing it.

## Planning estimates

Budget **12–15 minutes** on an RTX A6000 with both manifests in place and comparable streaming throughput. Allow about **18–21 minutes** if regenerating them. These estimates exclude provisioning. The first run took 950 s. Subtract 363 s for the manifest scan, add 114 s for the second learning rate and replace the previous 77 s evaluation with an estimated 100–200 s including diagnostics. That gives 724–824 s before rounding and startup variation. The new evaluation time is unmeasured.

| Stage | Rerun budget |
| --- | --- |
| Install, smoke, credentials | 51 + 19 + 7 s |
| Manifests | Local validation and process startup, or about 363 s to regenerate |
| Cache | 317 s |
| BC sweep | 2 × 114 s |
| Evaluation | 100–200 s |
| Preflight and archive | Allow extra seconds for local checks and compression |

Manifest generation reads the chosen shards once for IDs (12–24 GB). Cache construction reads the selected training shards again (10–21 GB), and evaluation rereads the validation shards (about 2–4 GB). Budget roughly 24–49 GB of streaming on a first run. The last shard of each split may be read only in part during manifest generation.

Preflight requires 30 GiB free. Reserve 15–25 GiB for environment, downloads and build caches. The float16 cache needs up to 800,000 × 1,036 × 2 bytes (about 1.55 GiB) plus headers. Training briefly uses twice that much host RAM to combine shards. Allow several GiB for temporary files and logs. TFRecords stream directly. The cache defaults to `/workspace/cache/cp1` and can be moved with `CP1_CACHE`.

## Check the rerun

Use both reviewed manifests in `manifests/`. Rebuild the cache and checkpoint together. Old targets and weights use different units. Each learning rate (1e-4 and 3e-4) gets 25 epochs with the same seed, shuffled training order and held-out 5% of cache batches. Compare `runs[].epochs` and `selected` in the losses file. Selection minimizes validation MSE over all epochs and rates. The archive includes the winning checkpoint and both histories.

BC divides acceleration by 2 m/s² (IDM's normal acceleration scale) and curvature by 0.03 m⁻¹ (roughly a 33 m turn radius). A 0.01 m⁻¹ error therefore contributes ten times as much normalized residual as with the bicycle limit. The linear head can represent tighter turns. The checkpoint supplies both scales at inference. Bicycle dynamics clips to ±6 m/s² and ±0.3 m⁻¹ at 0.1 s intervals. Pairs below 1 m/s at either endpoint are omitted because curvature depends on heading change divided by short travel distance. This reduces supervision for stopping and restarting. Compare losses only within the new convention.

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

Compare the digest with the launcher's final SHA-256. Verify the results JSON, best-validation BC msgpack, per-epoch train and validation MSE in `checkpoints/cp1.losses.json`, current log, both manifests and `run_info.json` with Git revision, package freeze, GPU information and timings. Archive timing covers packing through the metadata snapshot. The terminal shows final elapsed time and checksum. Keep artifacts private and copy only the two reviewed manifest JSON files back into the repository for the first manifest commit. Terminating the pod destroys local files.
