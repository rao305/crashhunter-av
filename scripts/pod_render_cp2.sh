#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
mkdir -p logs
log="logs/pod_render_cp2_$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee -a "$log") 2>&1
begin=$SECONDS
export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1
artifacts=${CP2_ARTIFACTS:-/workspace/cp2_artifacts}
archive=${OUT_TARBALL:-/workspace/crashhunter_cp2_artifacts.tar.gz}
cache=${CP2_CACHE:-/workspace/cache/cp2}/validation
source_mode=${RENDER_SOURCE:-cache}
out=$(mktemp -d /workspace/cp2_clips.XXXXXXXX)
bundle=/workspace/crashhunter_cp2_clips.tar.gz

stage() {
    local label=$1 start=$SECONDS
    shift
    printf '%s start %s\n' "$(date -u -Is)" "$label"
    "$@"
    printf '%s end %s elapsed %ss\n' "$(date -u -Is)" "$label" "$((SECONDS-start))"
}

install_deps() {
    if ! command -v uv >/dev/null; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
    fi
    unset VIRTUAL_ENV
    uv sync --frozen --extra dev --python 3.11
    local version
    version=$(.venv/bin/python -c 'from importlib.metadata import version; print(version("jax"))')
    uv pip install --python .venv/bin/python "jax[cuda12]==$version"
}

export -n GOOGLE_APPLICATION_CREDENTIALS_JSON
if [[ ! -d .venv ]]; then stage install install_deps; fi
if [[ ! -f $artifacts/mining/cp2_bank.npz ]]; then
    mkdir -p "$artifacts"
    stage extract tar -xzf "$archive" -C "$artifacts"
fi
if [[ $source_mode == cache && ! -f $cache/index.json ]]; then
    printf 'Validation cache index missing, switching to WOMD\n'
    source_mode=womd
fi
if [[ $source_mode == womd ]]; then
    export GOOGLE_APPLICATION_CREDENTIALS_JSON
    stage credentials .venv/bin/python -m crashhunter.pipelines.cp2 credentials
fi
selection=(--top-k "${RENDER_TOP_K:-4}")
if [[ -n ${RENDER_IDS:-} ]]; then
    read -r -a ids <<< "$RENDER_IDS"
    selection=(--ids "${ids[@]}")
fi
stage render .venv/bin/python scripts/render_cp2_clips.py --artifacts "$artifacts" \
    --source "$source_mode" --cache-dir "$cache" "${selection[@]}" --out "$out"
unset GOOGLE_APPLICATION_CREDENTIALS_JSON
stage pack tar -czf "$bundle" -C "$out" .
digest=$(sha256sum "$bundle")
printf '%s\nTotal elapsed %ss\n' "$digest" "$((SECONDS-begin))"
printf 'CP2 CLIPS DONE %s sha256=%s\n' "$bundle" "${digest%% *}"
