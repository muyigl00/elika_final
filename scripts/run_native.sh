#!/usr/bin/env bash
set -Eeuo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
config="${1:-configs/benchmark.yaml}"
if [[ $# -gt 0 ]]; then shift; fi

if [[ "${config}" = /* || ! -f "${ROOT_DIR}/${config}" ]]; then
  echo "[NATIVE_RUN pid=$$] ERROR config must be an existing project-relative file: ${config}" >&2
  exit 2
fi

mkdir -p "${ROOT_DIR}/recordings" "${ROOT_DIR}/log"
run_id="${SLURM_JOB_ID:-$(date -u +%Y%m%dT%H%M%SZ)_$$}"
output="${RUN_OUTPUT:-${ROOT_DIR}/recordings/run_${run_id}}"
device="${SHAHED_DEVICE:-0}"
if [[ "${SIM_USE_GPU:-1}" != "1" ]]; then device=cpu; fi

echo "[NATIVE_RUN pid=$$] config=${config} device=${device} output=${output}"
exec bash "${ROOT_DIR}/scripts/native_exec.sh" python "${ROOT_DIR}/scripts/benchmark.py" \
  --config "${ROOT_DIR}/${config}" --device "${device}" --output "${output}" "$@"
