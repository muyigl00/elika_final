#!/usr/bin/env bash
#SBATCH --job-name=shahed_native
#SBATCH --account=es_es
#SBATCH --partition=gpu1
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=log/shahed-native-%j.out
#SBATCH --error=log/shahed-native-%j.err

set -Eeuo pipefail
ROOT_DIR="${SLURM_SUBMIT_DIR}"
config="${1:-configs/benchmark.yaml}"
if [[ $# -gt 0 ]]; then shift; fi
cd "${ROOT_DIR}"
module load "${CUDA_MODULE:-devel/cuda/12.8}" 2>/dev/null || \
  echo "[SLURM_NATIVE pid=$$] WARN CUDA module unavailable; using driver/Pixi CUDA libraries"
export SIM_USE_GPU=1
export SIM_CPU_THREADS="${SIM_CPU_THREADS:-2}"
export SIM_BLAS_THREADS="${SIM_BLAS_THREADS:-2}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
exec srun --ntasks=1 --cpu-bind=cores bash scripts/run_native.sh "${config}" "$@"
