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
    assert [line.strip() for line in text.splitlines() if "$" in line and "GOOGLE" in line] == [
        "if [[ -z ${GOOGLE_APPLICATION_CREDENTIALS_JSON:-} ]]; then"
    ]
    assert text.index("gpu_smoke.py") < text.index("4-manifests") < text.index("5-cache")
