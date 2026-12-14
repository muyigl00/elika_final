#!/usr/bin/env bash
set -Eeuo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
mode=auto
case "${1:-}" in
  --local) mode=local; shift ;;
  --slurm) mode=slurm; shift ;;
esac
cd "${ROOT_DIR}"

if [[ "${mode}" == local ]]; then
  exec bash scripts/run_native.sh "$@"
fi
if [[ "${mode}" == auto ]] && ! command -v sbatch >/dev/null 2>&1; then
  exec bash scripts/run_native.sh "$@"
fi
if ! command -v sbatch >/dev/null 2>&1; then
  echo "[RUN pid=$$] ERROR --slurm requested but sbatch is unavailable" >&2
  exit 2
fi
exec bash scripts/run_benchmark.sh "$@"
