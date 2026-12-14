#!/usr/bin/env bash
#SBATCH --job-name=shahed_onnx
#SBATCH --account=es_es
#SBATCH --partition=gpu1
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=log/shahed-onnx-%j.out
#SBATCH --error=log/shahed-onnx-%j.err

set -Eeuo pipefail
ROOT_DIR="${SLURM_SUBMIT_DIR}"
cd "${ROOT_DIR}"
module load "${CUDA_MODULE:-devel/cuda/12.8}" 2>/dev/null || true
export SIM_USE_GPU=1
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
exec srun --ntasks=1 --cpu-bind=cores bash scripts/export_onnx.sh "$@"
