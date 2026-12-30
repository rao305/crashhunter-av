#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# For a git archive, pass GIT_COMMIT=<source-sha> bash scripts/pod_run_cp2.sh
umask 077
# shellcheck source=scripts/pod_guard.sh
source scripts/pod_guard.sh
stamp=$(date -u +%Y%m%dT%H%M%SZ)
export PATH="$PATH:$HOME/.local/bin" PYTHONUNBUFFERED=1
archive=${OUT_TARBALL:-$workspace/crashhunter_cp2_artifacts.tar.gz}
guard_start CP2 "logs/pod_cp2_${stamp}.log" "logs/times_${stamp}.tsv"

preflight() {
    printf "Plan (s) preflight 10 install 60 smoke 30 credentials 15 manifests 10 BC 10 (optional rebuild 1200) cache 1800 calibrate 60 tune 2x%s train %s eval 600 mine 30 pack 30\n" "$tune" "$train"
    if [[ -f $BC_CHECKPOINT ]]; then printf "BC present true\n"; else printf "BC present false\n"; fi
    [[ $ego == bc || $ego == idm ]] || exit 1
    gpu_preflight
    python3 --version
    df -h "$workspace"
    if (( $(df -Pk "$workspace" | awk 'END {print $4}') < 50*1024*1024 )); then
        printf 'Need 50 GiB free on /workspace\n' >&2
        exit 1
    fi
    if ! PYTHONPATH=src python3 -c 'from crashhunter.utils.gcp_credentials import has_credentials; ok = has_credentials(); print(str(ok).lower()); raise SystemExit(int(not ok))'; then
        printf 'Missing pod credential secret\n' >&2
        exit 1
    fi
}

export BC_CHECKPOINT=${BC_CHECKPOINT:-$workspace/cp1.msgpack}
ego=${CP2_EGO:-bc}
tune=${CP2_TUNE_SECONDS:-1500}
train=${CP2_TRAIN_SECONDS:-5400}
pipeline=(.venv/bin/python -m crashhunter.pipelines.cp2)

bc_target() {
    if [[ $ego == idm ]]; then return; fi
    if [[ ! -f $BC_CHECKPOINT ]]; then
        if [[ ${CP2_TRAIN_BC:-0} != 1 ]]; then
            printf 'Missing BC checkpoint. Upload BC_CHECKPOINT or set CP2_TRAIN_BC=1\n' >&2
            exit 1
        fi
        .venv/bin/python -m crashhunter.pipelines.cp1 cache
        .venv/bin/python -m crashhunter.pipelines.cp1 train
        mkdir -p "$(dirname "$BC_CHECKPOINT")"
        if [[ ! checkpoints/cp1.msgpack -ef $BC_CHECKPOINT ]]; then
            cp checkpoints/cp1.msgpack "$BC_CHECKPOINT"
        fi
    fi
    local digest
    digest=$(sha256sum < "$BC_CHECKPOINT")
    if [[ -n ${BC_CHECKPOINT_SHA256:-} && ${digest%% *} != "$BC_CHECKPOINT_SHA256" ]]; then
        printf 'BC checkpoint SHA256 mismatch\n' >&2
        exit 1
    fi
    .venv/bin/python -c 'import os; from crashhunter.planners import bc; bc.load(os.environ["BC_CHECKPOINT"])'
}

stage 0-preflight preflight
export -n GOOGLE_APPLICATION_CREDENTIALS_JSON
stage 1-install install_deps
stage 2-smoke env JAX_PLATFORMS=cuda .venv/bin/python scripts/gpu_smoke.py
export GOOGLE_APPLICATION_CREDENTIALS_JSON
stage 3-credentials "${pipeline[@]}" credentials
stage 4-manifests "${pipeline[@]}" manifests
stage 5-bc bc_target
stage 6-cache "${pipeline[@]}" cache
stage 6-calibrate "${pipeline[@]}" calibrate
unset GOOGLE_APPLICATION_CREDENTIALS_JSON
stage 7-tune "${pipeline[@]}" tune --ego "$ego" --seconds "$tune"
stage 8-train "${pipeline[@]}" train --ego "$ego" --seconds "$train"
stage 9-eval "${pipeline[@]}" eval --ego "$ego"
stage 10-mine "${pipeline[@]}" mine
stage 11-pack "${pipeline[@]}" pack "$times" "$log" "$archive"
done_line "$archive"
