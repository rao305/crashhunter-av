# Setup and details

## Setup

Requires Python 3.11, uv, and ffmpeg for clips.

```sh
uv sync --extra dev
uv run ruff check .
JAX_PLATFORMS=cpu uv run pytest
```

## Credentials

WOMD credentials are read at runtime and never committed; `scripts/check_credentials.py` scans for them. The runbooks describe how credentials are injected as a pod secret and removed after each Python stage.

## Clip renderer

`scripts/render_cp2_clips.py` renders CP2 clips; with `--compare bc-robust` it renders BC and the robust planner side by side on the same scenario and adversary. Clips are GitHub Release assets: selected examples, not representative.

## Videos

- [CP2 trained adversary causes a side collision with the BC planner that log replay does not; the planner is at fault](https://github.com/rao305/crashhunter-av/releases/download/cp4-videos/cp2_bc_crash_3194f358bdaa9c35.mp4)
- [held-out bank scene, retrained adversary; BC has a planner-at-fault side collision (the adversary followed the rules) at 3.8 s; robust avoids it](https://github.com/rao305/crashhunter-av/releases/download/cp4-videos/cp3_heldout_save_retrained_1dba07c89b34f576.mp4)
- [held-out bank scene, retrained adversary; BC has a planner-at-fault side collision (the adversary followed the rules) at 4.8 s; robust avoids it](https://github.com/rao305/crashhunter-av/releases/download/cp4-videos/cp3_heldout_save_retrained_951282de886533f5.mp4)
- [held-out bank scene, retrained adversary; BC has a planner-at-fault side collision (the adversary followed the rules) at 3.0 s; robust avoids it](https://github.com/rao305/crashhunter-av/releases/download/cp4-videos/cp3_heldout_save_retrained_e0420d0bab440a4d.mp4)

## Runbooks and notes

- [CP1 pod runbook](cp1_pod_runbook.md)
- [CP2 pod runbook](cp2_pod_runbook.md)
- [CP3 pod runbook](cp3_pod_runbook.md)
- [CP2 results](cp2_results.md)
- [Related work](related_work.md)
