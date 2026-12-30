import shutil
import subprocess
from pathlib import Path


def test_script():
    script = Path("scripts/pod_run_cp1.sh")
    subprocess.run(["bash", "-n", script], check=True)
    if shutil.which("shellcheck"):
        subprocess.run(["shellcheck", script], check=True)
    text = script.read_text()
    assert "set -euo pipefail" in text and "set -x" not in text
    assert "echo $GOOGLE" not in text
    assert "has_credentials()" in text and "$GOOGLE" not in text and "${GOOGLE" not in text
    assert text.index("gpu_smoke.py") < text.index("4-manifests") < text.index("5-cache")


def test_revision(monkeypatch):
    from crashhunter.utils.revision import git_sha

    monkeypatch.setenv("GIT_COMMIT", "archive")
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "head\n")
    assert git_sha() == "archive"
    monkeypatch.delenv("GIT_COMMIT")
    assert git_sha() == "head"

    def missing(*a, **kw):
        raise OSError

    monkeypatch.setattr(subprocess, "check_output", missing)
    assert git_sha() is None


def test_analysis(tmp_path):
    import json
    import sys

    path = tmp_path / "results.json"
    row = dict(scenario_id="A", collision=True, offroad=False, progress=1)
    path.write_text(
        json.dumps(
            dict(
                scenarios=dict(
                    log_replay=[row], idm=[dict(row, collision_detail=dict(category="side"))]
                )
            )
        )
    )
    output = subprocess.check_output(
        [sys.executable, "scripts/analyze_cp1_results.py", path], text=True
    )
    assert "unattributed 1 A" in output and "side 1 A" in output
