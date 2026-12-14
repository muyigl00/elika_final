#!/usr/bin/env bash
set -Eeuo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
mode=auto
case "${1:-}" in
  --local) mode=local; shift ;;
  --slurm) mode=slurm; shift ;;
esac
cd "${ROOT_DIR}"
mkdir -p log
if [[ "${mode}" == local ]] || { [[ "${mode}" == auto ]] && ! command -v sbatch >/dev/null 2>&1; }; then
  exec bash scripts/run_intercept_native.sh "$@"
fi
command -v sbatch >/dev/null 2>&1 || {
  echo "[INTERCEPT_SUBMIT pid=$$] ERROR sbatch is unavailable" >&2
  exit 2
}
exec sbatch scripts/run_intercept.slurm "$@"
