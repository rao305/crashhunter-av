# CrashHunter

CrashHunter learns an adversary that crashes a behavior-cloned driving planner in Waymax, then retrains the planner on the crashes it finds.

![Held-out Waymo scene: the behavior-cloned planner crashes at 3.0 s, the fine-tuned planner avoids it](docs/figures/hero_cp3_save.gif)

CrashHunter stress-tests driving planners in Waymax, a JAX simulator, on real Waymo Open Motion Dataset (WOMD) scenes. It trains a PPO adversary to drive one nearby car realistically into a behavior-cloning (BC) waypoint planner, mines the planner-at-fault collisions (the adversary followed the rules), fine-tunes the planner on those crashes, and re-tests both on held-out scenarios it never trained on.

Finding rare failure cases is the expensive part of validating a self-driving stack. Replaying logged traffic barely exercises a planner, and synthetic fixtures cannot stand in for real road geometry. An adversary that actively seeks a collision surfaces the failures a release would otherwise miss. CrashHunter then answers the harder question: does retraining on the mined crashes actually help, judged on scenes held out of training with bootstrap intervals rather than a single rosy number.

## Key results

| Stage | Setting (n) | Measure | Replay / BC | Trained / robust |
| --- | --- | --- | --- | --- |
| CP2 | BC ego (997) | planner-at-fault collision | 6 (0.60%) | 108 (10.83%) |
| CP3 | frozen adversary (900) | planner-at-fault collision | 11 (1.22%) | 19 (2.11%) |
| CP3 | retrained adversary (900) | planner-at-fault collision | 35 (3.89%) | 43 (4.78%) |
| CP3 | held-out bank (60) | planner-at-fault collision, frozen | 60 | 56 |
| CP3 | held-out bank (60) | planner-at-fault collision, retrained | 56 (93.3%) | 49 (81.7%) |

The CP2 adversary caused planner-at-fault collisions (the adversary followed the rules) on 10.8% of 997 held-out scenes versus 0.6% for log replay. Fine-tuning helped on the mined crash scenes held out of training, but on the broader held-out validation set the robust planner regressed against the frozen adversary, so the done criteria were not met (issue [#24](https://github.com/rao305/crashhunter-av/issues/24)). A CPU rerun of the 60 held-out crash scenes against the retrained adversary gave 50 planner-at-fault collisions (the adversary followed the rules) for the robust planner versus 56 for BC (7 saves, 1 loss, exact McNemar p=0.070), one above the reported 49 for the robust planner; against the frozen adversary the rerun gave the robust planner 57 instead of the reported 56. See [results](docs/results.md).

## Clips

Clips are GitHub Release assets: selected examples, not representative.

![CP2 trained adversary causes a side collision with the BC planner; the left log-replay panel does not](docs/figures/cp2_bc_crash.gif)

![Another held-out save: BC crashes at 3.8 s on the left, the robust planner avoids it on the right](docs/figures/cp3_save_1dba.gif)

- [CP2 side-collision clip](https://github.com/rao305/crashhunter-av/releases/download/cp4-videos/cp2_bc_crash_3194f358bdaa9c35.mp4)
- [held-out save, BC crash at 3.8 s](https://github.com/rao305/crashhunter-av/releases/download/cp4-videos/cp3_heldout_save_retrained_1dba07c89b34f576.mp4)
- [held-out save, BC crash at 3.0 s (hero)](https://github.com/rao305/crashhunter-av/releases/download/cp4-videos/cp3_heldout_save_retrained_e0420d0bab440a4d.mp4)
- [held-out save, BC crash at 4.8 s](https://github.com/rao305/crashhunter-av/releases/download/cp4-videos/cp3_heldout_save_retrained_951282de886533f5.mp4)

The full video list and renderer notes are in [docs/details.md](docs/details.md).

## Setup and docs

Requires Python 3.11, uv, and ffmpeg for clips.

```sh
uv sync --extra dev
uv run ruff check .
JAX_PLATFORMS=cpu uv run pytest
```

- [Results](docs/results.md) · [Setup and details](docs/details.md)
- Runbooks: [CP1](docs/cp1_pod_runbook.md), [CP2](docs/cp2_pod_runbook.md), [CP3](docs/cp3_pod_runbook.md)
- [CP2 results](docs/cp2_results.md) · [Related work](docs/related_work.md)

## License

The code uses Waymax under the [Waymax License Agreement for Non-Commercial Use](https://github.com/waymo-research/waymax/blob/main/LICENSE), and WOMD under the Waymo Dataset License. Non-commercial research use only.
