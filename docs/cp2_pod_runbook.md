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

On the pod substitute the revision and checkpoint digest printed above. Run inside a persistent terminal session.

```bash
mkdir -p /workspace/crashhunter
cd /workspace/crashhunter
tar -xzf /workspace/cp2-source.tar.gz
GIT_COMMIT='<source-sha>' BC_CHECKPOINT=/workspace/cp1.msgpack \
BC_CHECKPOINT_SHA256='<checkpoint-sha256>' \
CP2_TUNE_SECONDS=1500 CP2_TRAIN_SECONDS=5400 bash scripts/pod_run_cp2.sh
```

For a clone use `GIT_COMMIT=$(git rev-parse HEAD)`. The override takes precedence over Git HEAD and a missing revision becomes null. The launcher installs uv if needed, syncs frozen Python 3.11 dependencies, installs the matching JAX CUDA extra and runs GPU smoke before checking GCS access to the first shard of each split. It verifies both committed manifests without regenerating them. A digest mismatch stops the run. Without a checkpoint, explicitly set `CP2_TRAIN_BC=1` to run CP1 cache and training and omit the digest for a new model. Retrieve that new BC file separately. To run the secondary IDM target set `CP2_EGO=idm` instead. It skips the checkpoint stage. Keep separate archives for each run.

## Budget

Planning estimates in seconds for a roughly 3.5 hour allocation follow. Actual compilation, transfer, compression and update times depend on the pod. These estimates have not been benchmarked on the target hardware.

| Stage | Seconds |
| --- | ---: |
| Preflight, install, smoke | 10 + 60 + 30 |
| Credentials, manifests, BC verification | 15 + 10 + 10 |
| Optional BC rebuild | 1200 extra |
| Scene cache | 1800 |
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

The archive contains `<scenario_id>_seed<seed>.mp4` files and `clips.json` with the renderer revision, frame counts, collision details, check status and per-file hashes. The launcher leaves the pod running.

For a fresh pod inject the same credential secret as in Launch and upload. Upload the source, original CP2 archive and matching BC checkpoint to `/workspace`, create the checkout directory and unpack the source there. Run `RENDER_SOURCE=womd GIT_COMMIT='<renderer-sha>' bash scripts/pod_render_cp2.sh`. This also happens automatically when the local validation index is missing. The archive's index alone cannot supply scenes. The loader probes first records to locate manifest shard boundaries, then streams the selected validation shards.

## Retrieval and termination

Wait for `CP2 DONE`. The launcher leaves the pod running because removing it destroys the local archive. Billing continues. On the receiving machine run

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
