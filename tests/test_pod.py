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


def test_archive_revision(tmp_path, monkeypatch):
    import json
    import runpy
    import tarfile

    pack = runpy.run_path("scripts/pack_cp1.py")["main"]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GIT_COMMIT", "fixture")
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: "mock")
    for name in (
        "results/cp1_baselines.json",
        "checkpoints/cp1.msgpack",
        "checkpoints/cp1.losses.json",
        "manifests/training.json",
        "manifests/validation.json",
        "logs/run.log",
        "times",
    ):
        path = Path(name)
        path.parent.mkdir(exist_ok=True)
        path.touch()
    pack(Path("times"), Path("logs/run.log"), Path("out.tar.gz"))
    with tarfile.open("out.tar.gz") as archive:
        info = json.load(archive.extractfile("run_info.json"))
    assert info["git_commit"] == "fixture" and "git_sha" not in info
