"""Materialize pod credentials without logging their contents."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

SOURCE = "GOOGLE_APPLICATION_CREDENTIALS_JSON"
PROC_ENV = Path("/proc/1/environ")


def _source(proc_path):
    if SOURCE in os.environ:
        return os.environ[SOURCE]
    try:
        entries = Path(proc_path).read_bytes().split(b"\0")
    except OSError:
        return None
    for entry in entries:
        key, sep, value = entry.partition(b"=")
        if sep and key == SOURCE.encode():
            return os.fsdecode(value)
    return None


def has_credentials(proc_path=PROC_ENV) -> bool:
    return bool(_source(proc_path))


def setup_credentials(proc_path=PROC_ENV) -> Path | None:
    content = _source(proc_path)
    if content is None:
        return None
    try:
        json.loads(content)
        content.encode("utf-8")
    except (ValueError, RecursionError):
        pass
    else:
        fd, name = tempfile.mkstemp(prefix="credentials-", suffix=".json")
        path = Path(name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                os.fchmod(stream.fileno(), 0o600)
                stream.write(content)
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = name
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return path
    raise ValueError("Invalid JSON in GOOGLE_APPLICATION_CREDENTIALS_JSON")


def cleanup_credentials(path: Path | None):
    if path is not None:
        if os.environ.get("GOOGLE_APPLICATION_CREDENTIALS") == str(path):
            del os.environ["GOOGLE_APPLICATION_CREDENTIALS"]
        path.unlink(missing_ok=True)
