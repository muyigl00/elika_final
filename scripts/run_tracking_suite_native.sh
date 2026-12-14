#!/usr/bin/env bash
set -Eeuo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "${ROOT_DIR}/recordings" "${ROOT_DIR}/log"
run_id="${SLURM_JOB_ID:-$(date -u +%Y%m%dT%H%M%SZ)_$$}"
output="${RUN_OUTPUT:-${ROOT_DIR}/recordings/tracking_suite_${run_id}}"
echo "[TRACKING_SUITE_RUN pid=$$] output=${output} args=$*"
exec bash "${ROOT_DIR}/scripts/native_exec.sh" python \
  "${ROOT_DIR}/scripts/tracking_suite.py" --output "${output}" "$@"
