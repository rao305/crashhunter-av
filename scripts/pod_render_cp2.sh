#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
# shellcheck source=scripts/pod_guard.sh
source scripts/pod_guard.sh
stamp=$(date -u +%Y%m%dT%H%M%SZ)
export PATH="$PATH:$HOME/.local/bin" PYTHONUNBUFFERED=1
archive=${OUT_TARBALL:-$workspace/crashhunter_cp2_artifacts.tar.gz}
guard_start 'CP2 CLIPS' "logs/pod_render_cp2_${stamp}.log" "logs/render_times_${stamp}.tsv"
artifacts=${CP2_ARTIFACTS:-$workspace/cp2_artifacts}
cache=${CP2_CACHE:-$workspace/cache/cp2}/validation
source_mode=${RENDER_SOURCE:-cache}
out=$(mktemp -d "$workspace/cp2_clips.XXXXXXXX")
bundle=$workspace/crashhunter_cp2_clips.tar.gz

export -n GOOGLE_APPLICATION_CREDENTIALS_JSON
if [[ ! -d .venv ]]; then
    stage preflight gpu_preflight
    stage install install_deps
    stage smoke env JAX_PLATFORMS=cuda .venv/bin/python scripts/gpu_smoke.py
fi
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
done_line "$bundle"
