# CP3 robust planner on an A5000

## Prepare the private inputs

Use an authorized CUDA 12 Ubuntu pod with an A5000, 8 vCPUs, preferably 48 GiB host RAM and at least 50 GiB free in /workspace. Provide Python 3, Git, curl, a configured runpodctl, RUNPOD_POD_ID and the WOMD secret GOOGLE_APPLICATION_CREDENTIALS_JSON through the pod secret manager. Leave tracing off. Use plain dataset paths. Keep the models, bank, caches, logs and results private.

From a clean revision containing CP3 and both reviewed manifests, put the winning CP1 checkpoint, the matching BC-target CP2 checkpoint and the filtered CP2 bank pair in a private directory outside Git. Use the filtered files from the [CP2 procedure](cp2_pod_runbook.md). Set INPUTS, POD_HOST and POD_PORT on the receiving machine. Save the printed revision and checksums.

```bash
git rev-parse HEAD
git archive --format=tar.gz -o "$INPUTS/source.tar.gz" HEAD
cd "$INPUTS"
sha256sum source.tar.gz cp1.msgpack cp2.msgpack cp2_bank_filtered.{npz,json} | tee SHA256SUMS
scp -P "$POD_PORT" source.tar.gz SHA256SUMS cp1.msgpack cp2.msgpack \
  cp2_bank_filtered.{npz,json} "root@$POD_HOST:/workspace/"
```

### Optional held-out bank

Before transferring inputs, run `uv run python scripts/split_cp3_bank.py "$INPUTS/cp2_bank_filtered.npz" --output "$INPUTS"` from the repository. It uses `runs/cp3-diag/bank_split.json` from the diagnosis. In both commands above replace `cp2_bank_filtered.{npz,json}` with `cp3_bank_train.{npz,json} held_out_bank.json`. In the launch command replace both occurrences of `cp2_bank_filtered.npz` with `cp3_bank_train.npz` and add these assignments before the script invocation.

```bash
CP3_HOLDOUT_BANK=/workspace/held_out_bank.json \
CP3_HOLDOUT_BANK_SHA256=$(awk '$2=="held_out_bank.json"{print $1}' ../SHA256SUMS) \
```

Preflight verifies the optional ID file digest. Use the training pair and holdout list together to keep all 97 bank scenes out of the primary comparison.

### Reserve rerun

To hold out 60 of the 97 scenes, generate a fresh split before transfer. Use the training pair and holdout list as above. Keep the split JSON for audit.

```bash
uv run python scripts/split_cp3_bank.py "$INPUTS/cp2_bank_filtered.npz" \
  --held-out-count 60 --split-output "$INPUTS/bank_split.json" --output "$INPUTS"
```

- Set `CP3_MINE_TRAIN=1` to mine on the same pod after cache and before training. Leave `CP3_TRAIN_BANK` unset to use the generated `mining/cp3_train_bank_filtered.npz`. The archive includes its sidecar and `mining/cp3_train_mining.json` with per-mode times and filter counts.
- To reuse a mined bank, leave mining off and supply `CP3_TRAIN_BANK`, its adjacent JSON and `CP3_TRAIN_BANK_SHA256`. Both banks share the bank sampling fraction and live/replay setting.
- Set `CP3_SELECT_EVERY=600` for snapshots at ten-minute intervals and at training end. Budget extra time for post-training scoring on disjoint training-cache subsets. The selected checkpoint drives retraining and evaluation. The archive retains `cp3_final.msgpack` and the selection table and timing in `cp3.losses.json`.

Mining and selection default to zero. CPU fixture timings do not estimate pod cost.

## Launch

On the pod compare SHA256SUMS with the local copy, then run the following in a persistent session with stdout forwarded to the container log. Replace the revision with the printed Git SHA. Arrange an external shutdown if no CP3 STAGE line appears within 15 minutes of startup.

```bash
set -eu
cd /workspace
sha256sum -c SHA256SUMS
mkdir -p crashhunter
tar -xzf source.tar.gz -C crashhunter
cd crashhunter
GIT_COMMIT='<source-revision>' \
BC_CHECKPOINT=/workspace/cp1.msgpack \
BC_CHECKPOINT_SHA256=$(awk '$2=="cp1.msgpack"{print $1}' ../SHA256SUMS) \
ADV_CHECKPOINT=/workspace/cp2.msgpack \
ADV_CHECKPOINT_SHA256=$(awk '$2=="cp2.msgpack"{print $1}' ../SHA256SUMS) \
CP3_BANK=/workspace/cp2_bank_filtered.npz \
CP3_BANK_SHA256=$(awk '$2=="cp2_bank_filtered.npz"{print $1}' ../SHA256SUMS) \
CP3_CACHE=/workspace/cache/cp3 CP3_TRAIN_SECONDS=5400 CP3_ADV_RETRAIN_SECONDS=2400 \
AUTO_TERMINATE_ON_FAILURE=1 IDLE_MINUTES=30 SUCCESS_IDLE_TERMINATE_MINUTES=60 \
OUT_TARBALL=/workspace/crashhunter_cp3_artifacts.tar.gz bash scripts/pod_run_cp3.sh
```

Preflight requires a GPU listing and a CUDA tensor operation or driver initialization and device count before installation. It verifies all three binary digests and the presence of the bank JSON. Installation uses the frozen environment and matching JAX CUDA extra. Smoke requires a jitted GPU operation. The credentials stage checks both splits. Manifest validation checks counts, digests and split disjointness.

Each stage logs CP3 STAGE, elapsed time and status. Heartbeats default to every 60 seconds. The CP3 watchdog ignores heartbeat-only output when measuring inactivity. Failure prints CP3 FAILED with stage, exit code and the last 50 log lines. Removal falls back to stop. Set AUTO_TERMINATE_ON_FAILURE=0 only for supervised debugging. Check shutdown externally. On success the detached timer removes the pod at the printed deadline. Set SUCCESS_IDLE_TERMINATE_MINUTES=0 to disable it. The shared guard uses /workspace/.cp2_keepalive, so avoid concurrent launches on one workspace.

## Time and cost

| Stage | Planned seconds | Basis |
| --- | ---: | --- |
| Preflight | 10 | GPU and local digests |
| Install | 220 | CP2 took 19–219 s |
| Smoke | 30 | CUDA compilation |
| Credentials | 15 | First shards |
| Manifests | 10 | Local checks |
| Cache | 1800 | CP2 took 1051 s for 10k train and 2k validation. Allow for retaining all validation rows and streaming variability. |
| Train | 5400 | CP2 took 5437 s. Fix time and let waypoint PPO throughput determine iterations. |
| Retrain | 2400 | Warm start with one rate, skipping the 3066 s CP2 sweep |
| Eval | 600 | CP2 took 37 s for 2 × 997 episodes. Allow for roughly four times the episodes, compilation, CP1 metrics and bootstrap. |
| Pack | 30 | Archive and checksum |

Plan for about 2.92 hours ($0.82 at $0.28/h), with a four-hour allowance ($1.12) plus provisioning and retrieval. These are projections. Budgets include compilation inside each fit and stop between iterations. Cache loading, compilation elsewhere, a final iteration and slow streaming can add time. Use an external spending limit if four hours is a hard cutoff.

## Training and replay

The Plan line prints the following overrides. The resolved ego config is saved in the loss history and results metadata.

| Variable | Default | Range and meaning |
| --- | --- | --- |
| CP3_KL_COEF | 1/4500 | Nonnegative KL weight, supplied as a decimal |
| CP3_SIGMA0 | 0.02 | Initial standard deviation in metres, exp(−4) through exp(1) |
| CP3_LR | 1e-5 | Positive learning rate |
| CP3_ADV_FRACTION | 0.5 | Fraction of all slots allocated to attacks, 0 to 1 |
| CP3_BANK_FRACTION | 0.25 | Fraction of attacks from the bank, 0 to 1 |
| CP3_BANK_LIVE | 0 | 0 replays recorded tracks, 1 runs the frozen adversary on the original bank scenes as in frozen evaluation |

`CP3_TRAIN_SECONDS` must be a positive integer. Set `CP3_ADV_RETRAIN_SECONDS=0` for a diagnostic run. This omits the retrained checkpoint and history, reports `{"skipped": true}` for each retrained mode and sets `done_criteria.passed` to false with reason `retrained adversary not run`.

**Stage check** — After about 15 minutes of training, average `by_source.normal.collision_not_at_fault` over recent iterations with normal episodes. It should be within a few percentage points of deterministic evaluation (~1–3%). **Stop the pod if this penalized collision rate is still above 10%.** Each source reports episode sums averaged over its slots. Offroad is the signed reward contribution. Ignore zero placeholders for sources with zero slots.

The training cache uses CP2 candidates. Validation keeps all scenes with a candidate flag for the attack subsets. A matching index and nonempty shards allow reuse. Use a separate CP3 cache root because a candidate-only validation cache is incomplete. The sampler draws with replacement using seed 0. Each batch reserves adv_fraction (0.5) for attacks and bank_fraction (0.25) of those for bank scenes, rounding counts to the nearest integer. The rest use logged traffic on training candidates. Live attacks use the frozen CP2 mean every five frames and convert controls at the current speed. Bank replay replaces only the selected vehicle's logged x, y, yaw and velocity components in its full validation scene. After the last valid sample the vehicle holds its pose at zero velocity.

From frame 10, replan every 0.1 s for up to 80 transitions. The actor starts with the CP1 weights and tracker. With CP3Config.increment_actions=True it differences the ten predicted ego-frame xy waypoints starting at the origin, and samples displacements from a diagonal Gaussian with 20 learned state-independent log standard deviations initialized to log(sigma0), clipped to [−4, 1]. Default sigma0 is 0.02 m per axis per 0.2 s segment. Cumulative summation restores waypoints for tracking. This limits the upward arc-length bias from independent position noise near stops. PPO log probabilities and both KL means use displacement coordinates. To reproduce run one set increment_actions=False, sigma0=0.3 and kl_coef=0.1. Run `uv run python scripts/diagnose_cp3.py --exploration` for local CPU checks. Pure pursuit feeds InvertibleBicycleModel. Deterministic inference uses the mean, exactly BC at initialization. A separate two-layer value MLP sees the same features.

The default KL weight is 0.5 × 0.1 × (0.02 / 0.3)² = 1/4500 ≈ 0.0002222222. Dividing by 0.02² gives 0.55556, half the run 1 value of 0.1 / 0.3² ≈ 1.11111 per squared metre before the shared factor of 0.5. PPO adds kl_coef times the active-step mean of KL(current || frozen BC) to the loss. Per step sum 0.5 × [exp(2d) − 1 − 2d + ((mean − BC mean)/sigma0)²] over coordinates, with d = log_std − log(sigma0). The reference uses fixed sigma0. Reward is the increment in CP1 route progress fraction, which is retained even when a collision ends the episode, minus 3 for a planner-at-fault collision (the adversary followed the rules) and 2 for ego off-road. Either ego overlap ends the episode: an adversary-at-fault overlap ends it without the -3 penalty, while a planner-at-fault collision (the adversary followed the rules) keeps the -3. Subtract 0.0001 per unit of absolute jerk above 10 m/s³, 0.001 per unit of absolute lateral acceleration above 3 m/s² and 0.005 per metre of logged path deviation beyond 2 m. CP3Config fixes weights and sampling before launch. The retrain stage initializes CP2 PPO from the supplied adversary, using its revised fault and kinematic rules against the deterministic robust ego on training candidates.

## Read the comparison

All training bank IDs are reserved as seen_bank, even if a short run samples only some. With the reviewed 97-scene bank expect 1903 held-out normal scenarios and 900 of the original 997 candidates in each attack mode. Both planners see the same ordered IDs. The separate seen_bank section repeats all three comparisons on those validation scenes. Only training uses the stored attack trajectories.

With the diagnosis split, 67 scenes enter `seen_bank` and 30 enter `held_out_bank`. The latter group is excluded from both other groups and never gates the verdict. For normal, frozen and retrained evaluation, its `primary.not_at_fault_collision` includes BC and robust counts, discordant counts (`bc_only`, `robust_only`), the exact two-sided McNemar p-value (`mcnemar_p`, 1 with no discordance) and the paired bootstrap interval for robust minus BC.

Normal runs use full CP1 rollouts and first-contact categories. For the supplementary normal fault measure apply the revised rule to the first overlapping slot. Attacks stop at the first ego failure and measure progress against the full route.

The primary metric for each attack mode is the planner-at-fault collision (the adversary followed the rules) rate under the revised CP2 rule, reported under that mode's `primary` key. It lists the BC and robust count, n, rate and bootstrap 95% interval, and the paired per-scene robust minus BC difference with its own paired bootstrap 95% interval. Any-collision, collision categories and at-fault counts remain secondary. `done_criteria` records the verdict: robust beats BC in a mode when the upper bound of that paired difference interval is below zero, and the run passes overall when it beats BC in both `frozen_adversary` and `retrained_adversary` and the held-out normal tolerance check passes. Bootstrap intervals use 1000 scenario resamples, seed 0; the confidence level, resample count and seed are CP3Config fields (`ci_level`, `bootstrap_samples`, `bootstrap_seed`). Paired intervals resample per-scene robust minus BC differences.

CP3Config.tolerance fixes three inclusive checks on held-out normal point estimates. Robust collision and off-road rates must each stay within +1.0 percentage point of the corresponding BC rate. Mean progress must be at least BC minus 0.02. All three must pass for the overall done-criteria verdict, together with beating BC in both attack modes. Intervals provide context. Use the paired BC reference because historical CP1 rates include the bank.

## Retrieve and terminate

Wait for CP3 DONE with the archive path, SHA-256 and deadline. On the receiving machine run

```bash
scp -P "$POD_PORT" "root@$POD_HOST:/workspace/crashhunter_cp3_artifacts.tar.gz" .
sha256sum crashhunter_cp3_artifacts.tar.gz
tar -tzf crashhunter_cp3_artifacts.tar.gz
```

Compare the digest to CP3 DONE. Check results/cp3_robust.json for input hashes, revision, configs, denominators, timings, paired comparisons and tolerance. Verify checkpoints/cp3.msgpack (mean, log standard deviations, value and CP1 inference spec), checkpoints/cp3_adversary.msgpack, both .losses.json histories, cache indexes, log, timings and run_info.json. Packing captures the log and timings through the archive snapshot. Inspect iteration JSON lines for losses, KL, entropy, reward components and source counts.

After verifying the private download, run on the pod from /workspace/crashhunter

```bash
OUT_TARBALL=/workspace/crashhunter_cp3_artifacts.tar.gz EXPECTED_SHA256='<download-digest>' \
  CONFIRM_TERMINATE=1 bash scripts/pod_finish.sh
```

The finish script cancels the timer before checking the digest. Confirm termination externally even if verification fails. Pod-local files disappear on removal.
