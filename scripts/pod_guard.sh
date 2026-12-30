#!/usr/bin/env bash
# Shared by the CP2 and CP3 launchers and the detached timer.
workspace=${WORKSPACE:-/workspace}
marker=$workspace/.cp2_keepalive

terminate_pod() {
    local action rc
    if [[ ${AUTO_TERMINATE_ON_FAILURE:-1} != 1 ]]; then
        echo 'Automatic failure termination disabled'
        return 1
    fi
    if [[ -z ${RUNPOD_POD_ID:-} ]]; then
        echo 'Missing RUNPOD_POD_ID'
        return 1
    fi
    if ! command -v runpodctl >/dev/null; then
        echo 'Missing runpodctl'
        return 1
    fi
    for action in remove stop; do
        rc=0
        runpodctl "$action" pod "$RUNPOD_POD_ID" >/dev/null 2>&1 || rc=$?
        printf 'runpodctl %s pod rc=%s\n' "$action" "$rc"
        if (( rc == 0 )); then return 0; fi
    done
    return 1
}

gpu_preflight() {
    local listing
    if ! listing=$(nvidia-smi -L) || [[ ! $listing =~ [^[:space:]] ]]; then
        echo 'GPU preflight failed: nvidia-smi -L must list a GPU'
        exit 1
    fi
    printf '%s\n' "$listing"
    python3 - <<'PY'
try:
    import torch
except ImportError:
    import ctypes
    cuda = ctypes.CDLL("libcuda.so.1")
    count = ctypes.c_int()
    if cuda.cuInit(0) or cuda.cuDeviceGetCount(ctypes.byref(count)) or count.value < 1:
        raise SystemExit("CUDA driver preflight failed: cuInit or device count")
else:
    if not torch.cuda.is_available() or (torch.ones(1, device="cuda") + 1).item() != 2:
        raise SystemExit("CUDA preflight failed: torch requires a working GPU")
PY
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

cleanup() {
    local rc=$?
    trap '' USR1
    if [[ -n $monitor ]]; then
        kill "$monitor" 2>/dev/null || :
        wait "$monitor" 2>/dev/null || :
    fi
    if [[ -n $worker ]]; then kill -KILL -- "-$worker" 2>/dev/null || :; fi
    if (( rc )); then
        printf '%s FAILED stage=%s rc=%s%s\n' "$prefix" "$label" "$rc" "$reason"
        tail -n 50 "$log" || :
        terminate_pod || :
    fi
    exit "$rc"
}

cancel_timer() {
    if [[ -e $marker ]]; then
        touch "$marker"
        : > "$marker.pid"
    fi
}

guard_start() {
    prefix=$1
    label=preflight
    reason='' monitor='' worker=''
    log=$2
    times=$3
    begin=$SECONDS
    trap cleanup EXIT
    trap 'reason=" reason=idle"; exit 124' USR1
    trap 'exit 143' TERM
    trap 'exit 130' INT
    mkdir -p logs
    touch "$log"
    # Each background job leads its own process group for timeout cleanup.
    set -m
    if [[ $prefix == CP2 || $prefix == CP3 ]]; then
        python3 scripts/pod_watchdog.py "$log" "$$" "$prefix" &
        monitor=$!
    fi
    cancel_timer
}

finish_worker() {
    local rc=$?
    if [[ -n $beat ]]; then kill "$beat" 2>/dev/null || :; fi
    # Drain tee before printing a failure tail or advancing to pack.
    exec >&- 2>&-
    wait "$logger" || rc=$?
    exit "$rc"
}

stage() {
    label=$1
    local start=$SECONDS status=0
    shift
    printf '%s STAGE %s start\n' "${prefix%% *}" "$label" | tee -a "$log"
    (
        set +m
        exec > >(tee -a "$log") 2>&1
        logger=$!
        beat=''
        trap finish_worker EXIT
        printf '%s start %s\n' "$(date -u -Is)" "$label"
        case "$prefix:$label" in
            CP3:*|*install|*:5-bc|*:render)
                python3 scripts/pod_watchdog.py --heartbeat "$label" &
                beat=$!
                ;;
        esac
        "$@"
    ) &
    worker=$!
    wait "$worker" || status=$?
    worker=
    printf '%s end %s elapsed %ss status %s\n' "$(date -u -Is)" "$label" "$((SECONDS-start))" "$status" | tee -a "$log"
    printf '%s\t%s\n' "$label" "$((SECONDS-start))" >> "$times"
    return "$status"
}

done_line() {
    local file=$1 digest minutes deadline=disabled seconds snapshot
    digest=$(sha256sum "$file")
    printf '%s\nTotal elapsed %ss\n' "$digest" "$((SECONDS-begin))" | tee -a "$log"
    minutes=${SUCCESS_IDLE_TERMINATE_MINUTES:-60}
    seconds=$(awk -v m="$minutes" 'BEGIN {print m*60}')
    if [[ $seconds != 0 ]]; then
        # Arm with a sentinel mtime so an immediate touch differs even on coarse clocks.
        touch -d @0 "$marker"
        deadline=$(date -u -d "+$seconds seconds" -Is)
        # Snapshot before detaching so even an immediate render cancels this timer.
        snapshot=$(stat -c %y "$marker")
        nohup bash scripts/pod_guard.sh timer "$seconds" "$snapshot" \
            </dev/null >>"$log" 2>&1 &
        echo "$!" > "$marker.pid"
    fi
    printf '%s DONE %s sha256=%s deadline=%s (tarball lost on termination)\n' \
        "$prefix" "$file" "${digest%% *}" "$deadline"
}

if [[ ${BASH_SOURCE[0]} == "$0" && ${1:-} == timer ]]; then
    sleep "$2" || exit 1
    if [[ $(cat "$marker.pid") == "$$" && $(stat -c %y "$marker") == "$3" ]]; then
        AUTO_TERMINATE_ON_FAILURE=1 terminate_pod
    fi
fi
