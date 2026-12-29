import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/check_credentials.py"


@pytest.mark.parametrize(
    ("name", "body", "exit_code"),
    [
        ("my-credentials-new.json", "{}", 1),
        ("application_default_credentials.json", "{}", 1),
        ("user.json", '{"type": "authorized_user"}', 1),
        ("key.json", r'[{"private\u005fkey":"sensitive"}]', 1),
        ("bad.json", '{"private_key": "sensitive",', 1),
        ("bad-user.json", '{"type":"authorized_user",', 1),
        ("safe.json", '{"private_key_id":"sensitive","type":"public"}', 0),
        ("safe.txt", '{"private_key":"sensitive"}', 0),
        ("broken.json", "{", 0),
    ],
)
def test_guard(tmp_path, name, body, exit_code):
    path = tmp_path / name
    path.write_text(body)
    result = subprocess.run([sys.executable, SCRIPT, path], capture_output=True, text=True)
    assert result.returncode == exit_code
    assert (str(path) in result.stderr) == bool(exit_code)
    assert "sensitive" not in result.stderr + result.stdout


def test_repository():
    subprocess.run([sys.executable, SCRIPT], check=True)
