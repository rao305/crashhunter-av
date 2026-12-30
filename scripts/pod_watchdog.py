"""Image Python only. Wake the launcher's interruptible wait on log silence."""

import os
import signal
import sys
import time
from pathlib import Path


def main(mode, target, prefix=None):
    start = time.monotonic()
    if mode == "--heartbeat":
        while True:
            time.sleep(float(os.getenv("HEARTBEAT_SECONDS", "60")))
            print(f"heartbeat stage={target} elapsed={time.monotonic() - start:.0f}", flush=True)

    log = Path(mode)
    idle = float(os.getenv("IDLE_MINUTES", "20")) * 60
    poll = float(os.getenv("WATCHDOG_POLL_SECONDS", "30"))
    previous = log.stat().st_size
    while os.getppid() == int(target):
        time.sleep(poll)
        size = log.stat().st_size if log.exists() else 0
        if size != previous:
            progress = True
            if prefix == "CP3" and size > previous:
                with log.open("rb") as stream:
                    stream.seek(previous)
                    progress = any(not line.startswith(b"heartbeat stage=") for line in stream)
            if progress:
                start = time.monotonic()
            previous = size
        if time.monotonic() - start >= idle:
            os.kill(int(target), signal.SIGUSR1)
            return


if __name__ == "__main__":
    main(*sys.argv[1:])
