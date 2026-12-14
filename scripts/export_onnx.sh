#!/usr/bin/env bash
set -Eeuo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export SIM_USE_GPU="${SIM_USE_GPU:-1}"
exec bash "${ROOT_DIR}/scripts/native_exec.sh" \
  python "${ROOT_DIR}/scripts/export_onnx.py" "$@"
