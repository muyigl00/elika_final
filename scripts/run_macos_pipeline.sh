#!/usr/bin/env bash
set -Eeuo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
run_id="$(date -u +%Y%m%dT%H%M%SZ)_$$"
output="${RUN_OUTPUT:-${ROOT_DIR}/results/pipeline_performance_macos_${run_id}}"
exec bash "${ROOT_DIR}/scripts/macos_exec.sh" python "${ROOT_DIR}/scripts/pipeline_performance.py" \
  --device "${SHAHED_DEVICE:-mps}" --output "${output}" "$@"
