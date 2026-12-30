#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# For a git archive, pass GIT_COMMIT=<source-sha> bash scripts/pod_run_cp1.sh
umask 077
mkdir -p logs
stamp=$(date -u +%Y%m%dT%H%M%SZ)
log="logs/pod_cp1_${stamp}.log"
times="logs/times_${stamp}.tsv"
archive=${OUT_TARBALL:-/workspace/crashhunter_cp1_artifacts.tar.gz}
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
# shellcheck disable=SC2034  # read inside the EXIT trap
begin=$SECONDS
trap 'printf "Total elapsed %ss\n" "$((SECONDS-begin))" | tee -a "$log"' EXIT

stage() {
    local label=$1 start=$SECONDS status=0
    shift
    printf '%s start %s\n' "$(date -u -Is)" "$label" | tee -a "$log"
    # Use a separate shell with errexit for multi-command stages.
    set +e
    (set -euo pipefail; "$@") 2>&1 | tee -a "$log"
    status=$?
    set -e
    printf '%s end %s elapsed %ss status %s\n' "$(date -u -Is)" "$label" "$((SECONDS-start))" "$status" | tee -a "$log"
    printf '%s\t%s\n' "$label" "$((SECONDS-start))" >> "$times"
    return "$status"
}

preflight() {
    nvidia-smi
    python3 --version
    df -h /workspace
    if (( $(df -Pk /workspace | awk 'END {print $4}') < 30*1024*1024 )); then
        printf 'Need 30 GiB free on /workspace\n' >&2
        exit 1
    fi
    if ! PYTHONPATH=src python3 -c 'from crashhunter.utils.gcp_credentials import has_credentials; ok = has_credentials(); print(str(ok).lower()); raise SystemExit(int(not ok))'; then
        printf 'Missing pod credential secret\n' >&2
        exit 1
    fi
}

install_deps() {
    if ! command -v uv >/dev/null; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
    fi
    unset VIRTUAL_ENV
    uv sync --frozen --extra dev --python 3.11
    local jax_version
    jax_version=$(.venv/bin/python -c 'from importlib.metadata import version; print(version("jax"))')
    uv pip install --python .venv/bin/python "jax[cuda12]==$jax_version"
}

pack() {
    .venv/bin/python scripts/pack_cp1.py "$times" "$log" "$archive"
    printf 'Artifact %s\n' "$archive"
    sha256sum "$archive"
}

stage 0-preflight preflight
export -n GOOGLE_APPLICATION_CREDENTIALS_JSON
stage 1-install install_deps
stage 2-smoke .venv/bin/python scripts/gpu_smoke.py
export GOOGLE_APPLICATION_CREDENTIALS_JSON
for step in 3-credentials 4-manifests 5-cache 6-train 7-eval; do
    stage "$step" .venv/bin/python -m crashhunter.pipelines.cp1 "${step#*-}"
done
unset GOOGLE_APPLICATION_CREDENTIALS_JSON
stage 8-pack pack
