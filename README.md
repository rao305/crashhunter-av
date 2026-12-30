# CrashHunter

CrashHunter stress-tests driving planners in Waymax, a JAX simulator, on real Waymo Open Motion Dataset (WOMD) scenes. It trains a PPO adversary to crash an ego behavior-cloning (BC) waypoint planner, retrains the planner on crashes, then evaluates both on held-out scenarios.

## Setup

Requires Python 3.11, uv, and ffmpeg for clips.

```sh
uv sync --extra dev
uv run ruff check .
JAX_PLATFORMS=cpu uv run pytest
```

## Credentials

WOMD credentials: read at runtime, never committed; `scripts/check_credentials.py` scans for them.

## Results

Synthetic scenes are only unit-test fixtures, never in results or clips. Docs: [CP1](docs/cp1_pod_runbook.md), [CP2](docs/cp2_pod_runbook.md), [CP2 results](docs/cp2_results.md), [CP3](docs/cp3_pod_runbook.md), [related work](docs/related_work.md).

| Stage | Setting (n) | Measure | Replay / BC | Trained / robust |
| --- | --- | --- | --- | --- |
| CP1 | log replay (2,000) | collision, off-road, progress | 16 (0.80%), 15 (0.75%), 1.000 | — |
| CP1 | IDM (2,000) | collision, off-road, progress | 51 (2.55%), 15 (0.75%), 0.988 | — |
| CP1 | BC (2,000) | collision, off-road, progress | 35 (1.75%), 51 (2.55%), 0.983 | — |
| CP2 | BC ego (997) | not-at-fault collision | 6 (0.60%) | 108 (10.83%) |
| CP2 | BC ego (997) | any ego collision | 8 (0.80%) | 243 (24.37%) |
| CP3 | normal traffic (1,903) | not-at-fault collision | 25 | 25 |
| CP3 | normal traffic (1,903) | ego collision, off-road, progress | 34, 48, 0.982 | 38, 48, 0.981 |
| CP3 | frozen adversary (900) | not-at-fault collision | 11 (1.22%) | 19 (2.11%), +0.89 pp [0.11, 1.67] |
| CP3 | retrained adversary (900) | not-at-fault collision | 35 (3.89%) | 43 (4.78%), +0.89 pp [-0.11, 1.89] |
| CP3 | held-out bank (60) | not-at-fault collision, frozen | 60 | 56, -6.67 pp [-13.33, -1.67] |
| CP3 | held-out bank (60) | not-at-fault collision, retrained | 56 (93.3%) | 49 (81.7%), -11.67 pp [-21.67, -3.33] |

CP3 run 3 evaluates the robust planner's selected checkpoint (iteration 4103); normal-traffic tolerance passed. Done criteria were not met: robust does not beat BC in either adversarial mode on the general held-out set. Frozen adversary: 19 vs 11 not-at-fault collisions of 900 (+0.89 pp, CI +0.11 to +1.67; issue #24, significant). Retrained adversary: 43 vs 35 (+0.89 pp, CI -0.11 to +1.89, crossing zero). Only gain: 60 held-out mined crash scenes, small selected set, 56 vs 60 frozen (p=0.125) and 49 vs 56 retrained (p=0.039).

Note: CPU re-rollout (same 60 held-out bank scenes, same checkpoints) matched BC counts but gave robust 50 not-at-fault collisions vs reported 49 against the retrained adversary (7 saves, 1 loss vs 8 and 1) and 57 vs 56 against the frozen one. Table keeps run 3 numbers.

## Videos

Clips are GitHub Release assets: selected examples, not representative.

- [CP2 trained adversary causes a side collision with the BC planner that log replay does not; the adversary is not at fault](https://github.com/rao305/crashhunter-av/releases/download/RELEASE_TAG/cp2_bc_crash_75ae707721eb23b4.mp4)
- [held-out bank scene, retrained adversary; BC has a not-at-fault side collision at 3.8 s, robust avoids it](https://github.com/rao305/crashhunter-av/releases/download/RELEASE_TAG/cp3_heldout_save_retrained_1dba07c89b34f576.mp4)
- [held-out bank scene, retrained adversary; BC has a not-at-fault side collision at 4.8 s, robust avoids it](https://github.com/rao305/crashhunter-av/releases/download/RELEASE_TAG/cp3_heldout_save_retrained_951282de886533f5.mp4)
- [held-out bank scene, retrained adversary; BC has a not-at-fault side collision at 3.0 s, robust avoids it](https://github.com/rao305/crashhunter-av/releases/download/RELEASE_TAG/cp3_heldout_save_retrained_e0420d0bab440a4d.mp4)

`scripts/render_cp2_clips.py` renders CP2 clips; with `--compare bc-robust` it renders BC and the robust planner side by side on the same scenario and adversary.

## License

The code uses Waymax under the [Waymax License Agreement for Non-Commercial Use](https://github.com/waymo-research/waymax/blob/main/LICENSE), and WOMD under the Waymo Dataset License. Non-commercial research use only.
