#!/usr/bin/env bash
set -Eeuo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "${ROOT_DIR}/recordings" "${ROOT_DIR}/log"
run_id="${SLURM_JOB_ID:-$(date -u +%Y%m%dT%H%M%SZ)_$$}"
output="${RUN_OUTPUT:-${ROOT_DIR}/recordings/intercept_${run_id}}"
echo "[INTERCEPT_RUN pid=$$] output=${output} args=$*"
exec bash "${ROOT_DIR}/scripts/native_exec.sh" python "${ROOT_DIR}/scripts/intercept_sim.py" \
  --config "${ROOT_DIR}/configs/intercept.yaml" --output "${output}" "$@"
