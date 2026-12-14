#!/usr/bin/env bash
#SBATCH --job-name=shahed_pipe_perf
#SBATCH --account=es_es
#SBATCH --partition=gpu1
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=log/pipeline-perf-%j.out
#SBATCH --error=log/pipeline-perf-%j.err

set -Eeuo pipefail
ROOT_DIR="${SLURM_SUBMIT_DIR}"
cd "${ROOT_DIR}"
module load "${CUDA_MODULE:-devel/cuda/12.8}" 2>/dev/null || \
  echo "[PIPELINE_PERF_SLURM pid=$$] WARN CUDA module unavailable; using Pixi CUDA libraries"
export SIM_USE_GPU=1
export SIM_CPU_THREADS="${SIM_CPU_THREADS:-4}"
export SIM_BLAS_THREADS="${SIM_BLAS_THREADS:-2}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
run_id="${SLURM_JOB_ID}"
output="${ROOT_DIR}/results/pipeline_performance_${run_id}"
source_file="${PIPELINE_SOURCE:-${ROOT_DIR}/recordings/tracking_suite_152922/case_01_max_right_turn_300/intercept_rgb.mp4}"
frames="${PIPELINE_FRAMES:-300}"
mkdir -p "${ROOT_DIR}/results" "${ROOT_DIR}/log"
echo "[PIPELINE_PERF_SLURM pid=$$] source=${source_file} output=${output} frames=${frames}"
nvidia-smi --query-gpu=index,name,driver_version,memory.total,power.limit --format=csv
exec srun --ntasks=1 --cpu-bind=cores bash scripts/native_exec.sh \
  python scripts/pipeline_performance.py \
  --source "${source_file}" --output "${output}" --frames "${frames}" "$@"
