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
export CP3_KL_COEF=${CP3_KL_COEF:-0.00022222222222222223}
export CP3_SIGMA0=${CP3_SIGMA0:-0.02}
export CP3_LR=${CP3_LR:-1e-5}
export CP3_BANK_FRACTION=${CP3_BANK_FRACTION:-0.25}
export CP3_ADV_FRACTION=${CP3_ADV_FRACTION:-0.5}
export CP3_BANK_LIVE=${CP3_BANK_LIVE:-0}
export CP3_HOLDOUT_BANK=${CP3_HOLDOUT_BANK:-}
export CP3_MINE_TRAIN=${CP3_MINE_TRAIN:-0}
export CP3_SELECT_EVERY=${CP3_SELECT_EVERY:-0}
mined=mining/cp3_train_bank_filtered.npz
export CP3_TRAIN_BANK=${CP3_TRAIN_BANK:-}
if [[ $CP3_MINE_TRAIN == 1 && -z $CP3_TRAIN_BANK ]]; then
    CP3_TRAIN_BANK=$mined
fi
pipeline=(.venv/bin/python -m crashhunter.pipelines.cp3)

verify() {
    local digest
    [[ -s $2 ]] || { echo "Missing $1"; exit 1; }
    digest=$(sha256sum < "$2")
    [[ ${digest%% *} == "$3" ]] || { echo "$1 SHA256 mismatch"; exit 1; }
}

preflight() {
    printf 'Plan (s) preflight 10 install 220 smoke 30 credentials 15 manifests 10 cache 1800 train %s retrain %s eval 600 pack 30 CP3_KL_COEF=%s CP3_SIGMA0=%s CP3_LR=%s CP3_BANK_FRACTION=%s CP3_ADV_FRACTION=%s CP3_BANK_LIVE=%s CP3_HOLDOUT_BANK=%s CP3_MINE_TRAIN=%s CP3_TRAIN_BANK=%s CP3_TRAIN_BANK_SHA256=%s CP3_SELECT_EVERY=%s\n' "$CP3_TRAIN_SECONDS" "$CP3_ADV_RETRAIN_SECONDS" "$CP3_KL_COEF" "$CP3_SIGMA0" "$CP3_LR" "$CP3_BANK_FRACTION" "$CP3_ADV_FRACTION" "$CP3_BANK_LIVE" "$CP3_HOLDOUT_BANK" "$CP3_MINE_TRAIN" "$CP3_TRAIN_BANK" "${CP3_TRAIN_BANK_SHA256:-}" "$CP3_SELECT_EVERY"
    [[ $CP3_MINE_TRAIN == 0 || $CP3_MINE_TRAIN == 1 ]] || { echo 'Invalid CP3_MINE_TRAIN'; exit 1; }
    if [[ $CP3_MINE_TRAIN == 1 ]]; then
        [[ $CP3_TRAIN_BANK == "$mined" ]] || { echo "Mining writes $mined"; exit 1; }
    elif [[ -n $CP3_TRAIN_BANK ]]; then
        verify CP3_TRAIN_BANK "$CP3_TRAIN_BANK" "${CP3_TRAIN_BANK_SHA256:-}"
        [[ $CP3_TRAIN_BANK == *.npz && -s ${CP3_TRAIN_BANK%.npz}.json ]] || { echo 'Missing training bank pair'; exit 1; }
    fi
    gpu_preflight
    verify BC_CHECKPOINT "$BC_CHECKPOINT" "${BC_CHECKPOINT_SHA256:-}"
    verify ADV_CHECKPOINT "$ADV_CHECKPOINT" "${ADV_CHECKPOINT_SHA256:-}"
    verify CP3_BANK "$CP3_BANK" "${CP3_BANK_SHA256:-}"
    if [[ -n $CP3_HOLDOUT_BANK ]]; then
        verify CP3_HOLDOUT_BANK "$CP3_HOLDOUT_BANK" "${CP3_HOLDOUT_BANK_SHA256:-}"
    fi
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
if [[ $CP3_MINE_TRAIN == 1 ]]; then
    stage 5b-mine "${pipeline[@]}" mine
    if [[ -n ${CP3_TRAIN_BANK_SHA256:-} ]]; then
        verify CP3_TRAIN_BANK "$CP3_TRAIN_BANK" "$CP3_TRAIN_BANK_SHA256"
    fi
fi
stage 6-train "${pipeline[@]}" train
stage 7-retrain "${pipeline[@]}" retrain
stage 8-eval "${pipeline[@]}" eval
stage 9-pack "${pipeline[@]}" pack "$times" "$log" "$archive"
done_line "$archive"
