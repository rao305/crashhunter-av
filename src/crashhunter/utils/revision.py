import os
import subprocess


def git_sha():
    if revision := os.getenv("GIT_COMMIT"):
        return revision
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
            ).strip()
            or None
        )
    except (OSError, subprocess.CalledProcessError):
        return None
