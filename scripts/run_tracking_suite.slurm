#!/usr/bin/env bash
#SBATCH --job-name=shahed_tracking_suite
#SBATCH --account=es_es
#SBATCH --partition=gpu1
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=log/shahed-tracking-suite-%j.out
#SBATCH --error=log/shahed-tracking-suite-%j.err

set -Eeuo pipefail
ROOT_DIR="${SLURM_SUBMIT_DIR}"
cd "${ROOT_DIR}"
module load "${CUDA_MODULE:-devel/cuda/12.8}" 2>/dev/null || \
  echo "[TRACKING_SUITE_SLURM pid=$$] WARN CUDA module unavailable; using Pixi CUDA libraries"
export SIM_USE_GPU=1
export SIM_CPU_THREADS="${SIM_CPU_THREADS:-4}"
export SIM_BLAS_THREADS="${SIM_BLAS_THREADS:-2}"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
exec srun --ntasks=1 --cpu-bind=cores bash scripts/run_tracking_suite_native.sh "$@"
