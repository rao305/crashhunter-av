"""Reject credential files without printing their contents."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERN = re.compile(r'"(?:private_key"\s*:|type"\s*:\s*"authorized_user")')


def walk(root):
    for directory, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in {".git", ".venv"}]
        for name in files:
            yield Path(directory) / name


def repository_files():
    try:
        names = subprocess.check_output(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        yield from walk(ROOT)
    else:
        for name in names.split(b"\0"):
            if name:
                yield ROOT / os.fsdecode(name)


def contains_secret(value):
    if isinstance(value, dict):
        return (
            "private_key" in value
            or value.get("type") == "authorized_user"
            or any(map(contains_secret, value.values()))
        )
    return isinstance(value, list) and any(map(contains_secret, value))


def suspect(path):
    if not path.name.lower().endswith(".json"):
        return False
    if "credentials" in path.name.lower():
        return True
    content = path.read_text(encoding="utf-8-sig", errors="replace")
    try:
        return contains_secret(json.loads(content))
    except (ValueError, RecursionError):
        return bool(PATTERN.search(content))


def main(args):
    failed = False
    for target in map(Path, args) if args else repository_files():
        for path in walk(target) if target.is_dir() else (target,):
            try:
                if not path.is_file() or not suspect(path):
                    continue
            except OSError:
                pass
            print(f"Credential check failed: {path}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
