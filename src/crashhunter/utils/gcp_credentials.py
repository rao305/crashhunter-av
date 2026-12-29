"""Materialize pod credentials without logging their contents."""

import json
import os
import tempfile
from pathlib import Path


def setup_credentials() -> Path | None:
    content = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS_JSON")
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
