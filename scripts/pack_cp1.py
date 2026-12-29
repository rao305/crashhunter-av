"""Archive only explicitly selected pod artifacts."""

import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path


def capture(*args):
    return subprocess.check_output(args, text=True).strip()


def main(times, log, archive):
    start = time.monotonic()
    durations = {
        key: int(value) for key, value in (line.split() for line in times.read_text().splitlines())
    }
    info = Path("logs/run_info.json")
    try:
        sha = capture("git", "rev-parse", "HEAD")
    except (OSError, subprocess.CalledProcessError):
        sha = None
    metadata = dict(
        git_sha=sha,
        pip_freeze=capture("uv", "pip", "freeze", "--python", sys.executable).splitlines(),
        nvidia_smi=capture("nvidia-smi"),
        seconds=durations,
    )
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "w:gz") as tar:
        for path in (
            "results/cp1_baselines.json",
            "checkpoints/cp1.msgpack",
            "checkpoints/cp1.losses.json",
            "manifests/training.json",
            "manifests/validation.json",
            log,
        ):
            tar.add(path, recursive=False)
        durations["8-pack"] = round(time.monotonic() - start, 3)
        info.write_text(json.dumps(metadata, indent=2) + "\n")
        tar.add(info, arcname="run_info.json")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
