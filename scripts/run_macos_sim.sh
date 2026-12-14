#!/usr/bin/env bash
set -Eeuo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
config="${1:-configs/benchmark.yaml}"
if [[ $# -gt 0 ]]; then shift; fi
[[ "${config}" != /* && -f "${ROOT_DIR}/${config}" ]] || {
  echo "[MACOS_SIM pid=$$] ERROR config must be an existing project-relative file: ${config}" >&2
  exit 2
}
run_id="$(date -u +%Y%m%dT%H%M%SZ)_$$"
output="${RUN_OUTPUT:-${ROOT_DIR}/recordings/macos_${run_id}}"
exec bash "${ROOT_DIR}/scripts/macos_exec.sh" python "${ROOT_DIR}/scripts/benchmark.py" \
  --config "${ROOT_DIR}/${config}" --device "${SHAHED_DEVICE:-mps}" --output "${output}" "$@"
