# CP2 GPU pod runbook

## Launch and upload

Use an authorized RunPod CUDA 12 Ubuntu image with an A40 or A5000, 8 vCPUs, preferably 48 GiB host RAM, and at least 50 GiB free on ephemeral storage under `/workspace`. Allow dependency downloads and WOMD access. Inject `GOOGLE_APPLICATION_CREDENTIALS_JSON` through the runtime secret manager. Keep shell tracing disabled. The CP1 helper falls back to PID 1's environment and removes temporary credentials on exit. Preflight prints only presence. Use plain WOMD paths without embedded secrets.

On the receiving machine set `POD_HOST` and `POD_PORT` from the SSH endpoint. From a clean checkout containing the CP2 revision and both reviewed manifests, upload the source and the winning CP1 checkpoint. Keep the local digest for verification.

```bash
git archive --format=tar.gz HEAD > /tmp/cp2-source.tar.gz
git rev-parse HEAD
sha256sum checkpoints/cp1.msgpack
scp -P "$POD_PORT" /tmp/cp2-source.tar.gz checkpoints/cp1.msgpack "root@$POD_HOST:/workspace/"
```

For an A5000, use this launch command on the pod with the revision and checkpoint digest printed above. Run as the container command or forward stdout to the container log from a persistent session. Provision a configured `runpodctl` on PATH and `RUNPOD_POD_ID` before startup. The external launcher must terminate the pod if no `CP2 STAGE` line appears in the container log within 15 minutes of pod start. An in-script watchdog cannot detect a script that never starts.

```bash
mkdir -p /workspace/crashhunter
cd /workspace/crashhunter
tar -xzf /workspace/cp2-source.tar.gz
export AUTO_TERMINATE_ON_FAILURE=1 IDLE_MINUTES=20 WATCHDOG_POLL_SECONDS=30
export HEARTBEAT_SECONDS=60 SUCCESS_IDLE_TERMINATE_MINUTES=60
GIT_COMMIT='<source-sha>' BC_CHECKPOINT=/workspace/cp1.msgpack \
BC_CHECKPOINT_SHA256='<checkpoint-sha256>' \
CP2_TUNE_SECONDS=1500 CP2_TRAIN_SECONDS=5400 bash scripts/pod_run_cp2.sh
```

For a clone use `GIT_COMMIT=$(git rev-parse HEAD)`. The override takes precedence over Git HEAD and a missing revision becomes null. The launcher installs uv if needed, syncs frozen Python 3.11 dependencies, installs the matching JAX CUDA extra and runs GPU smoke before checking GCS access to the first shard of each split. It verifies both committed manifests without regenerating them. A digest mismatch stops the run. Without a checkpoint, explicitly set `CP2_TRAIN_BC=1` to run CP1 cache and training and omit the digest for a new model. Retrieve that new BC file separately. To run the secondary IDM target set `CP2_EGO=idm` instead. It skips the checkpoint stage. Keep separate archives for each run.

## Progress and shutdown

Each stage prints `CP2 STAGE <name> start`, beginning with `0-preflight`. Before any uv work, `nvidia-smi -L` must succeed and list a GPU. Image Python checks PyTorch CUDA availability and a tensor operation, falling back to the driver via ctypes (`cuInit` and `cuDeviceGetCount`) when PyTorch cannot be imported. After install, `JAX_PLATFORMS=cuda` smoke requires a GPU backend, device and jitted GPU matrix product. A fresh render install uses the same checks.

The run watchdog polls log size every `WATCHDOG_POLL_SECONDS` (30 by default). After `IDLE_MINUTES` (20 by default) without growth it stops the run with `rc=124 reason=idle`. Long stages emit heartbeats every `HEARTBEAT_SECONDS` (60 by default), including installation, compilation and holdout scoring. Cache progress appears every 100 scenes. Heartbeats show liveness only. A stalled computation can still emit them, so enforce an independent allocation deadline.

On failure look for `CP2 FAILED stage=<name> rc=<n>` or `CP2 CLIPS FAILED stage=<name> rc=<n>` followed by the last 50 log lines. By default the script attempts pod removal, then stop if removal fails. Set `AUTO_TERMINATE_ON_FAILURE=0` to debug manually. Check pod state externally if the CLI or pod ID is missing or shutdown fails.

**Download the tarball before the UTC deadline on the DONE line. Termination destroys local files.** The detached timer defaults to 60 minutes. Set `SUCCESS_IDLE_TERMINATE_MINUTES=0` to disable it independently of failure handling. SCP does not extend the deadline. Starting render cancels the old timer via `/workspace/.cp2_keepalive` and successful render starts a fresh window. Reapply the exports in a new shell. Running `pod_finish.sh`, even a dry run, cancels the timer, so complete shutdown manually afterward.

## Budget

Planning estimates in seconds for a roughly 3.5 hour allocation follow. Actual compilation, transfer, compression and update times depend on the pod. These estimates have not been benchmarked on the target hardware.

| Stage | Seconds |
| --- | ---: |
| Preflight, install, smoke | 10 + 60 + 30 |
| Credentials, manifests, BC verification | 15 + 10 + 10 |
| Optional BC rebuild | 1200 extra |
| Scene cache | 1800 |
| Validation calibration | 60 |
| Tuning | 2 × 1500 plus scoring |
| Training | 5400 |
| Evaluation, mining, packing | 600 + 30 + 30 |

Budgets include PPO compilation and are checked between complete iterations. Allow extra time for loading shards and scoring. For isolated retries use `.venv/bin/python -m crashhunter.pipelines.cp2 train --ego bc --seconds 5400 --max-iterations 100000` with the same environment and prior stages. The launcher numbers stages in `logs/times_*.tsv` and tees output to `logs/pod_cp2_*.log`.

## Selection and evaluation

One pass through each CP1 manifest builds compressed shards of up to 256 full SimulatorStates under `CP2_CACHE` (default `/workspace/cache/cp2`). Each process loads only the split it uses into host memory. All 128 object slots, 91 frames and the complete map remain available. Index entries follow shard order and include scenario ID and selected slot. SHA-256 uses the CP1 sorted-ID digest.

At frame 10 reject an invalid logged SDC (`ego_invalid`). The existing selector considers valid non-SDC vehicles, prefers the nearest in the adjacent strip within 30 m, then the nearest within 30 m, then the nearest anywhere. Reject missing vehicles (`no_vehicle`), distances above 30 m (`too_far`), any missing frame through 90 inclusive (`invalid_horizon`) or speed below 1 m/s both at frame 10 and on average over frames 11–90 (`stationary`). Count the first reason only. Never substitute a second vehicle.

Each iteration samples 256 training candidates. PPO holds a command for five frames and reapplies clipping each frame. The ego replans at 10 Hz. Other traffic replays the log. Episodes end at ego collision, ego off-road or frame 90. Seed zero fixes the held-out 5% of training candidates (rounded up). Compare 3e-4 and 1e-4 by deterministic collision rate minus realism-penalty rate, preferring the first on ties. Restart on all training candidates with the winner.

Inspect `results/cp2_adversary.json` for manifest denominators (10,000 training and 2,000 validation), rejection counts, configuration, timing and hashes. Both modes use only qualifying validation scenes with the same ego planner. Collision categories use CP1's first overlapping slot and scenario bootstrap intervals over all candidates. Collision steps are absolute frame indices. Fault share uses collided scenes only and is null without collisions. Realism flags cover any kinematic infeasibility, adversary off-road, more than 4 m from its logged polyline or adversary fault. Maximum divergence measures distance to the time-matched logged position. Evaluation throughput counts executed frames across both modes.

## Clips

After `CP2 DONE`, keep the pod running until you retrieve and verify the clips. The bank lacks the map and surrounding traffic. Reuse the live validation cache and the original BC checkpoint. On the receiving machine upload the source revision containing the renderer and record its SHA.

```bash
git archive --format=tar.gz HEAD > /tmp/cp2-source.tar.gz
git rev-parse HEAD
scp -P "$POD_PORT" /tmp/cp2-source.tar.gz "root@$POD_HOST:/workspace/"
```

On the same pod unpack over the checkout to preserve `.venv`. Supply the renderer revision printed above and reuse any custom `CP2_CACHE`, `BC_CHECKPOINT` or `OUT_TARBALL` settings.

```bash
cd /workspace/crashhunter
tar -xzf /workspace/cp2-source.tar.gz
GIT_COMMIT='<renderer-sha>' bash scripts/pod_render_cp2.sh
```

The launcher extracts the run archive into `/workspace/cp2_artifacts` if needed. Set `CP2_ARTIFACTS` to a separate directory per run to avoid reusing a previous extraction. Set `RENDER_IDS` to space-separated bank IDs or adjust `RENDER_TOP_K` (default 4). Selection favors clean entries, rotates through collision categories and breaks ties by collision frame and ID.

The left panel replays the selected vehicle's log. The right runs the trained policy. Both use the evaluation ego planner. Each panel freezes at its terminal frame. Seed zero must reproduce the bank collision frame, category and valid adversary positions within 0.05 m, with collision-free replay. For additional unchecked policy samples invoke `.venv/bin/python scripts/render_cp2_clips.py --artifacts /workspace/cp2_artifacts --seeds 0 1 2` directly. The CLI writes to `clips/cp2` by default. Use `--allow-mismatch` only for diagnosis. It warns and marks affected clips with `MISMATCH`.

Wait for `CP2 CLIPS DONE`. On the receiving machine retrieve the private archive and compare its SHA-256 with the final line.

```bash
scp -P "$POD_PORT" "root@$POD_HOST:/workspace/crashhunter_cp2_clips.tar.gz" .
sha256sum crashhunter_cp2_clips.tar.gz
mkdir -p clips/cp2
tar -xzf crashhunter_cp2_clips.tar.gz -C clips/cp2
```

The archive contains `<scenario_id>_seed<seed>.mp4` files and `clips.json` with the renderer revision, frame counts, collision details, check status and per-file hashes. The pod stays up until the new deadline.

For a fresh pod inject the same credential secret as in Launch and upload. Upload the source, original CP2 archive and matching BC checkpoint to `/workspace`, create the checkout directory and unpack the source there. Run `RENDER_SOURCE=womd GIT_COMMIT='<renderer-sha>' bash scripts/pod_render_cp2.sh`. This also happens automatically when the local validation index is missing. The archive's index alone cannot supply scenes. The loader probes first records to locate manifest shard boundaries, then streams the selected validation shards.

## Retrieval and termination

Wait for `CP2 DONE`. Retrieve the archive before the printed deadline. Billing continues. On the receiving machine run

```bash
scp -P "$POD_PORT" "root@$POD_HOST:/workspace/crashhunter_cp2_artifacts.tar.gz" .
sha256sum crashhunter_cp2_artifacts.tar.gz
tar -tzf crashhunter_cp2_artifacts.tar.gz
```

Compare the digest to the final line. Check for results, `checkpoints/cp2.msgpack`, losses and tuning JSON, both cache indexes, the current log and timings, and `run_info.json` with revision, package freeze, GPU and timings through the archive snapshot. Keep all artifacts private. Never commit the bank or cache.

`mining/cp2_bank.json` describes the stacked arrays in `mining/cp2_bank.npz`. Entries require a trained collision and collision-free replay for the same ID. Each trajectory includes frame 10 and up to 80 subsequent frames. Invalid padding follows termination. Actions are applied acceleration and curvature per transition with zero padding. These held-out examples are for analysis. Keep them out of training to preserve validation independence.

After verifying the downloaded archive, on the pod set the digest from the **downloaded copy**. Use the same `OUT_TARBALL` override as the launcher if applicable. The helper requires the pod-provided `RUNPOD_POD_ID` and a configured runpodctl for removal. The first invocation is a dry run. The second irreversibly removes the pod after repeating verification.

```bash
export EXPECTED_SHA256='<downloaded-sha256>'
bash scripts/pod_finish.sh
CONFIRM_TERMINATE=1 bash scripts/pod_finish.sh
```

## CP2 metric updates

After cache construction the launcher runs `.venv/bin/python -m crashhunter.pipelines.cp2 calibrate` and packs `outputs/cp2_kinematics.json`. For a standalone retry use `.venv/bin/python scripts/calibrate_kinematics.py --cache "$CP2_CACHE/validation"`. Check p50, p90, p99 and p99.9 of absolute motion signals on contiguous valid selected-adversary samples from frame 10 at speeds ≥2 m/s. Review p99 before setting config thresholds for the next run. Calibration never silently changes the policy objective.

Read `not_at_fault_collision` first. Its category rates use the full candidate denominator. Fault requires pair overlap and a rear impact, dominant lateral intrusion or recent short-gap cut-in. The provisional limits for acceleration, jerk, lateral acceleration and curvature are 8 m/s², 20 m/s³, 8 m/s² and 0.3/m. Require three consecutive excesses of one signal. Gate turning metrics below 2 m/s. Applied-control violations and acceleration above 32 m/s² flag immediately.

Drift means `max_path_deviation_m` exceeds the configured 4 m threshold. Reward charges the excess each step. Inspect `max_time_divergence_m` and `time_divergence_over_20m` separately for timing changes. These are diagnostic only. See [the archived run analysis](cp2_results.md) for old definitions and offline limitations.
