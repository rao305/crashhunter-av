# CP1 pod runbook

## Launch

Run the WOMD pipeline only on the pod. The development box never runs these stages. Local tests use synthetic records in temporary directories.

Use a fresh Ubuntu RunPod PyTorch image with CUDA 12 compatible drivers, an RTX 4090 (24 GB), 8 vCPUs, 32 GB host RAM and 60 GB container disk. Use ephemeral storage under `/workspace`. No network volume is needed. Allow outbound access to dependency hosts and GCS. Confirm WOMD access for the authorized account before provisioning.

Inject `GOOGLE_APPLICATION_CREDENTIALS_JSON` as a RunPod secret. Never paste its value into a shell, argument, repository file or log. Leave shell tracing disabled. Each Python stage creates a private temporary credential file in its own process and removes it on exit through a finally block. The smoke test runs before the credential setup and data stages.

From the cloned repository root run

```bash
bash scripts/pod_run_cp1.sh
```

The launcher requires Python 3, Git, curl and standard Ubuntu shell tools. It installs uv if missing, syncs the frozen Python 3.11 environment, adds CUDA 12 support for the locked JAX version and uses the locked TensorFlow wheel's built-in GCS support. It stops on failure. Inspect `logs/pod_cp1_<timestamp>.log` for the last stage. The credentials stage checks secret presence, JSON syntax and filesystem registration. It checks the first shard of each split with `tf.io.gfile.exists`, logging only the shard path and boolean result. A failed check stops the run before manifest generation.

The default root is `gs://waymo_open_dataset_motion_v_1_3_0`. Set `WOMD_ROOT` to override it, or provide complete `WOMD_TRAINING_PATH` and `WOMD_VALIDATION_PATH` patterns ending in `@1000` and `@150`. Use plain paths without embedded credentials. For example, training uses `uncompressed/tf_example/training/training_tfexample.tfrecord@1000` below the root. The subset rule is in the [README](../README.md). A mismatched manifest stops the run. Check configuration and provenance before replacing it.

## Planning estimates

These are estimates for a first run, without pod measurements. Budget roughly 30–150 minutes plus provisioning. GCS locality, CPU parsing, GPU compilation and package downloads can change the total substantially.

| Stage | Estimated time | Basis |
| --- | --- | --- |
| 0 Preflight | under 1 min | GPU, Python and free space checks |
| 1 Install | 4–15 min | Several GB of wheels plus Git checkout and environment setup |
| 2 GPU smoke | 1–2 min | JAX startup, compiled matrix product and jitted straight-scene IDM rollout with ego metrics |
| 3 Credentials | under 1 min | Python and TensorFlow startup, local setup and two shard probes |
| 4 Manifests | 3–17 min | Roughly 22 training and 7 validation shards, assuming 1–2 MB per example and 25–100 MB/s effective streaming for 12–24 GB plus startup. Existing manifests skip this pass. |
| 5 Cache | 7–35 min | Second training read of about 10–21 GB (2–14 min) plus up to 800k steps at an assumed 0.7–4k feature rows/s, including nearest-point selection. Parsing can overlap extraction. |
| 6 BC | 2–10 min | 25 epochs × up to 186 updates at batch 4096, plus a validation pass each epoch. A seeded split reserves 63 of 1,250 cache batches for validation, leaving up to 759,680 training rows. About 1.05M dense weights × 6 forward/backward FLOPs per weight × 19M examples gives roughly 120 TFLOP before validation. Allow extra time for compilation, shuffling, transfers and optimizer work. |
| 7 Evaluation | 15–65 min | 3 planners × 2,000 scenes × 80 steps = 480k planner frames. With 128 object slots, assume 140–650 frames/s plus validation streaming, compilation, road-edge metrics and bootstrap. |
| 8 Archive | under 1 min | Compress selected small artifacts locally |

Manifest generation reads the chosen shards once for IDs (12–24 GB). Cache construction reads the selected training shards again (10–21 GB), and evaluation rereads the validation shards (about 2–4 GB). Budget roughly 24–49 GB of streaming on a first run. The last shard of each split may be read only in part during manifest generation.

Preflight requires 30 GiB free. Reserve 15–25 GiB for environment, downloads and build caches. The float16 cache needs up to 800,000 × 1,036 × 2 bytes (about 1.55 GiB) plus headers. Training briefly uses twice that much host RAM to combine shards. Allow several GiB for temporary files and logs. TFRecords stream directly. The cache defaults to `/workspace/cache/cp1` and can be moved with `CP1_CACHE`.

## Recovery and retrieval

Rerunning the command verifies existing manifests and rebuilds the cache. For an isolated retry on the same configured pod, use `.venv/bin/python -m crashhunter.pipelines.cp1` with one of `credentials`, `manifests`, `cache`, `train` or `eval`. Keep the same environment and inputs for dependent stages. Standalone evaluation also accepts `.venv/bin/python -m crashhunter.eval.baselines --checkpoint checkpoints/cp1.msgpack --output results/cp1_baselines.json`.

Before terminating the pod, download `/workspace/crashhunter_cp1_artifacts.tar.gz` (override with `OUT_TARBALL`) through the pod file browser or use the SSH endpoint from RunPod on the receiving machine.

```bash
scp -P "$POD_PORT" "root@$POD_HOST:/workspace/crashhunter_cp1_artifacts.tar.gz" .
sha256sum crashhunter_cp1_artifacts.tar.gz
tar -tzf crashhunter_cp1_artifacts.tar.gz
```

Compare the digest with the launcher's final SHA-256. Verify the results JSON, best-validation BC msgpack, per-epoch train and validation MSE in `checkpoints/cp1.losses.json`, current log, both manifests and `run_info.json` with Git revision, package freeze, GPU information and timings. Archive timing covers packing through the metadata snapshot. The terminal shows final elapsed time and checksum. Keep artifacts private and copy only the two reviewed manifest JSON files back into the repository for the first manifest commit. Terminating the pod destroys local files.
