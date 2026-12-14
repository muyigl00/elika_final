#!/usr/bin/env bash
set -Eeuo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
[[ -x "${ROOT_DIR}/install/real/lib/shahed_real_observer/observer_node" ]] || {
  echo "[REAL_OBSERVER pid=$$] ERROR build missing; run: bash scripts/build_real.sh" >&2
  exit 2
}
exec bash "${ROOT_DIR}/scripts/native_exec.sh" \
  bash "${ROOT_DIR}/scripts/real/launch_observer.sh" "$@"
