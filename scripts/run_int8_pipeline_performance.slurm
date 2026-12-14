#!/usr/bin/env bash
#SBATCH --job-name=shahed_int8_pipe
#SBATCH --account=es_es
#SBATCH --partition=gpu1
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=log/int8-pipeline-%j.out
#SBATCH --error=log/int8-pipeline-%j.err

set -Eeuo pipefail
ROOT_DIR="${SLURM_SUBMIT_DIR}"
cd "${ROOT_DIR}"
module load "${CUDA_MODULE:-devel/cuda/12.8}" 2>/dev/null || \
  echo "[INT8_PIPELINE pid=$$] WARN CUDA module unavailable; using Pixi CUDA libraries"
export SIM_USE_GPU=1
export SIM_CPU_THREADS="${SIM_CPU_THREADS:-4}"
export SIM_BLAS_THREADS="${SIM_BLAS_THREADS:-2}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

run_id="${SLURM_JOB_ID}"
output="${ROOT_DIR}/results/int8_pipeline_performance_${run_id}"
engine_dir="${INT8_ENGINE_DIR:-${ROOT_DIR}/results/int8_quality_177242/engines}"
source_file="${PIPELINE_SOURCE:-${ROOT_DIR}/recordings/tracking_suite_152922/case_01_max_right_turn_300/intercept_rgb.mp4}"
frames="${PIPELINE_FRAMES:-600}"
mkdir -p "${output}" "${ROOT_DIR}/log"

cleanup() {
  status=$?
  jobs -pr | xargs -r kill 2>/dev/null || true
  echo "[INT8_PIPELINE pid=$$] cleanup exit=${status}"
  exit "${status}"
}
trap cleanup EXIT INT TERM

nvidia-smi --query-gpu=index,name,driver_version,memory.total,power.limit --format=csv

for size in 640 960 1920; do
  engine="${engine_dir}/shahed_yolo26n_p2_${size}_int8.engine"
  test -s "${engine}" || { echo "[INT8_PIPELINE pid=$$] ERROR missing engine=${engine}" >&2; exit 2; }
  profile="${size}_fp16_30hz"
  if [[ "${size}" == "1920" ]]; then
    profile="1920_fp16_30hz_stress"
  fi
  echo "[INT8_PIPELINE pid=$$] size=${size} engine=${engine}"
  srun --exclusive --ntasks=1 --cpu-bind=cores bash scripts/native_exec.sh \
    python scripts/pipeline_performance.py \
    --source "${source_file}" --model "${engine}" --precision-label INT8 \
    --output "${output}/${size}_int8" --frames "${frames}" \
    --profiles "${profile}" --modes both --device 0
done

echo "[INT8_PIPELINE pid=$$] complete output=${output}"
