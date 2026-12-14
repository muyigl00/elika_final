#!/usr/bin/env bash
set -Eeuo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT_DIR}/scripts/env.sh"
cd "${ROOT_DIR}"
export SIM_USE_GPU=0
exec bash "${ROOT_DIR}/scripts/native_exec.sh" bash "${ROOT_DIR}/scripts/real/build_workspace.sh"
