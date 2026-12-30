#!/usr/bin/env bash
set -euo pipefail

# shellcheck source=scripts/pod_guard.sh
source "$(dirname "$0")/pod_guard.sh"
cancel_timer
archive=${OUT_TARBALL:-$workspace/crashhunter_cp2_artifacts.tar.gz}
: "${EXPECTED_SHA256:?Set EXPECTED_SHA256 from the downloaded copy}"
: "${RUNPOD_POD_ID:?Missing RUNPOD_POD_ID}"
digest=$(sha256sum < "$archive")
if [[ ${digest%% *} != "$EXPECTED_SHA256" ]]; then
    printf 'Archive SHA256 mismatch. Refusing termination.\n' >&2
    exit 1
fi
if [[ ${CONFIRM_TERMINATE:-0} != 1 ]]; then
    printf 'Dry run. Verified archive. Would remove this pod.\n'
    exit 0
fi
runpodctl remove pod "$RUNPOD_POD_ID"
