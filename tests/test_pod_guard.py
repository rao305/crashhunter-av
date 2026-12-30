import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest


def test_shell_scripts():
    scripts = sorted(Path("scripts").glob("*.sh"))
    for script in scripts:
        subprocess.run(["bash", "-n", script], check=True)
    if shutil.which("shellcheck"):
        subprocess.run(["shellcheck", *scripts], check=True)


@pytest.fixture
def pod(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for path in Path("scripts").glob("pod_*"):
        shutil.copy(path, scripts)

    def stub(name, body):
        path = tmp_path / name
        path.write_text("#!/bin/bash\n" + body + "\n")
        path.chmod(0o700)

    stub("uv", "touch uv-called")
    stub("runpodctl", 'echo "$*" >> calls; echo private-output; exit "${REMOVE_RC:-0}"')
    (tmp_path / "python3").symlink_to(sys.executable)

    def run(*args, **settings):
        env = dict(
            HOME=str(tmp_path),
            WORKSPACE=str(tmp_path),
            PATH=f"{tmp_path}:/usr/bin:/bin",
            RUNPOD_POD_ID="test-pod",
            **settings,
        )
        return subprocess.run(
            ["bash", *args], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=5
        )

    return stub, run


@pytest.mark.parametrize(
    ("script", "prefix", "settings", "calls"),
    [
        ("run", "CP2", {}, ["remove pod test-pod"]),
        ("run", "CP2", {"AUTO_TERMINATE_ON_FAILURE": "0"}, []),
        ("render", "CP2 CLIPS", {"REMOVE_RC": "1"}, ["remove pod test-pod", "stop pod test-pod"]),
    ],
)
def test_preflight(pod, tmp_path, script, prefix, settings, calls):
    stub, run = pod
    stub("nvidia-smi", "exit 0")
    result = run(f"scripts/pod_{script}_cp2.sh", **settings)
    assert result.returncode != 0
    assert result.stdout.startswith("CP2 STAGE ")
    assert result.stdout.count(f"{prefix} FAILED stage=") == 1
    assert "private-output" not in result.stdout + result.stderr
    assert not (tmp_path / "uv-called").exists()
    record = tmp_path / "calls"
    assert (record.read_text().splitlines() if record.exists() else []) == calls


def test_idle(pod, tmp_path):
    stub, run = pod
    stub("nvidia-smi", "sleep 20")
    result = run("scripts/pod_run_cp2.sh", IDLE_MINUTES="0.005", WATCHDOG_POLL_SECONDS="0.05")
    assert result.returncode == 124
    assert result.stdout.count("CP2 FAILED") == 1
    assert "CP2 FAILED stage=0-preflight rc=124 reason=idle" in result.stdout
    assert (tmp_path / "calls").read_text() == "remove pod test-pod\n"


@pytest.mark.parametrize("cancel", [True, False])
def test_timer(pod, tmp_path, cancel):
    _, run = pod
    result = run(
        "-c",
        "set -eu; source scripts/pod_guard.sh; guard_start CP2 logs/run logs/times; stage test true; done_line logs/times",
        AUTO_TERMINATE_ON_FAILURE="0",
        SUCCESS_IDLE_TERMINATE_MINUTES="0.05",
    )
    if cancel:
        (tmp_path / ".cp2_keepalive").touch()
    assert result.returncode == 0, result.stderr
    assert "CP2 DONE" in result.stdout
    calls = tmp_path / "calls"
    if cancel:
        time.sleep(5)
        assert not calls.exists()
    else:
        deadline = time.monotonic() + 8
        while not calls.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert calls.exists()


def test_cpu_smoke():
    result = subprocess.run(
        [sys.executable, "scripts/gpu_smoke.py"],
        env={**os.environ, "JAX_PLATFORMS": "cpu"},
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "requires a JAX GPU" in result.stderr


def test_install_failure_tail(pod, tmp_path):
    stub, run = pod
    stub("uv", "seq 100; sleep 0.3; exit 7")
    result = run(
        "-c",
        "set -euo pipefail; source scripts/pod_guard.sh; "
        "guard_start CP2 logs/run logs/times; stage 1-install install_deps",
        HEARTBEAT_SECONDS="0.05",
    )
    assert result.returncode == 7, result
    assert "heartbeat stage=1-install" in result.stdout
    tail = result.stdout.split("CP2 FAILED stage=1-install rc=7\n")[1].splitlines()
    assert tail[:50] == (tmp_path / "logs/run").read_text().splitlines()[-50:]
    assert tail[50:] == ["runpodctl remove pod rc=0"]


@pytest.mark.parametrize("disable", [True, False])
def test_cp3_preflight(pod, tmp_path, disable):
    stub, run = pod
    stub("nvidia-smi", "exit 1")
    result = run("scripts/pod_run_cp3.sh", AUTO_TERMINATE_ON_FAILURE=str(int(not disable)))
    assert result.returncode and "CP3 FAILED stage=0-preflight rc=1" in result.stdout
    assert (tmp_path / "calls").exists() != disable
    assert not (tmp_path / "uv-called").exists()


def test_cp3_idle(pod, tmp_path):
    stub, run = pod
    stub("nvidia-smi", "sleep 20")
    result = run(
        "scripts/pod_run_cp3.sh",
        HEARTBEAT_SECONDS="0.05",
        IDLE_MINUTES="0.005",
        WATCHDOG_POLL_SECONDS="0.05",
    )
    assert result.returncode == 124
    assert "CP3 FAILED stage=0-preflight rc=124 reason=idle" in result.stdout
    assert (tmp_path / "calls").read_text() == "remove pod test-pod\n"


def test_cp3_digest(pod, tmp_path):
    stub, run = pod
    stub("nvidia-smi", "echo GPU")
    (tmp_path / "torch.py").write_text("""
class cuda:
    def is_available(): return True
class ones:
    def __init__(self,*args,**kwargs): pass
    def __add__(self,n): return self
    def item(self): return 2
""")
    (tmp_path / "cp1.msgpack").write_bytes(b"mock")
    result = run("scripts/pod_run_cp3.sh", BC_CHECKPOINT_SHA256="wrong")
    assert result.returncode and "BC_CHECKPOINT SHA256 mismatch" in result.stdout
    assert not (tmp_path / "uv-called").exists()


def test_cp3_mining(pod, tmp_path):
    _, run = pod
    script = "scripts/pod_run_cp3.sh"
    (tmp_path / "extra.npz").write_bytes(b"mock")
    result = run(
        script, CP3_TRAIN_BANK="extra.npz", CP3_TRAIN_BANK_SHA256="bad", CP3_SELECT_EVERY="300"
    )
    assert "CP3_TRAIN_BANK SHA256 mismatch" in result.stdout
    assert "CP3_SELECT_EVERY=300" in result.stdout
    body = (tmp_path / script).read_text()
    assert (
        body.index("stage 5-cache")
        < body.index("unset GOOGLE_APPLICATION_CREDENTIALS_JSON")
        < body.index("stage 5b-mine")
        < body.index("stage 6-train")
    )
