#!/usr/bin/env bash
set -Eeuo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
config="${1:-configs/benchmark.yaml}"
if [[ $# -gt 0 ]]; then shift; fi
if [[ "${config}" = /* || ! -f "${ROOT_DIR}/${config}" ]]; then
  echo "[SLURM_SUBMIT pid=$$] ERROR config must be an existing project-relative file: ${config}" >&2
  exit 2
fi
mkdir -p "${ROOT_DIR}/log"
cd "${ROOT_DIR}"
exec sbatch scripts/run_benchmark.slurm "${config}" "$@"
