#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
# shellcheck source=scripts/pod_guard.sh
source scripts/pod_guard.sh
stamp=$(date -u +%Y%m%dT%H%M%SZ)
export PATH="$PATH:$HOME/.local/bin" PYTHONUNBUFFERED=1
archive=${OUT_TARBALL:-$workspace/crashhunter_cp3_artifacts.tar.gz}
export IDLE_MINUTES=${IDLE_MINUTES:-30}
guard_start CP3 "logs/pod_cp3_${stamp}.log" "logs/times_cp3_${stamp}.tsv"
export BC_CHECKPOINT=${BC_CHECKPOINT:-$workspace/cp1.msgpack}
export ADV_CHECKPOINT=${ADV_CHECKPOINT:-$workspace/cp2.msgpack}
export CP3_BANK=${CP3_BANK:-$workspace/cp2_bank_filtered.npz}
export CP3_TRAIN_SECONDS=${CP3_TRAIN_SECONDS:-5400}
export CP3_ADV_RETRAIN_SECONDS=${CP3_ADV_RETRAIN_SECONDS:-2400}
pipeline=(.venv/bin/python -m crashhunter.pipelines.cp3)

verify() {
    local digest
    [[ -s $2 ]] || { echo "Missing $1"; exit 1; }
    digest=$(sha256sum < "$2")
    [[ ${digest%% *} == "$3" ]] || { echo "$1 SHA256 mismatch"; exit 1; }
}

preflight() {
    printf 'Plan (s) preflight 10 install 220 smoke 30 credentials 15 manifests 10 cache 1800 train %s retrain %s eval 600 pack 30\n' "$CP3_TRAIN_SECONDS" "$CP3_ADV_RETRAIN_SECONDS"
    gpu_preflight
    verify BC_CHECKPOINT "$BC_CHECKPOINT" "${BC_CHECKPOINT_SHA256:-}"
    verify ADV_CHECKPOINT "$ADV_CHECKPOINT" "${ADV_CHECKPOINT_SHA256:-}"
    verify CP3_BANK "$CP3_BANK" "${CP3_BANK_SHA256:-}"
    [[ $CP3_BANK == *.npz && -s ${CP3_BANK%.npz}.json ]] || { echo 'Missing bank pair'; exit 1; }
    if (( $(df -Pk "$workspace" | awk 'END {print $4}') < 50*1024*1024 )); then
        echo 'Need 50 GiB free'
        exit 1
    fi
}

stage 0-preflight preflight
export -n GOOGLE_APPLICATION_CREDENTIALS_JSON
stage 1-install install_deps
export JAX_PLATFORMS=cuda
stage 2-smoke .venv/bin/python scripts/gpu_smoke.py
export GOOGLE_APPLICATION_CREDENTIALS_JSON
stage 3-credentials "${pipeline[@]}" credentials
stage 4-manifests "${pipeline[@]}" manifests
stage 5-cache "${pipeline[@]}" cache
unset GOOGLE_APPLICATION_CREDENTIALS_JSON
stage 6-train "${pipeline[@]}" train
stage 7-retrain "${pipeline[@]}" retrain
stage 8-eval "${pipeline[@]}" eval
stage 9-pack "${pipeline[@]}" pack "$times" "$log" "$archive"
done_line "$archive"
