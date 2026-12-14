#!/usr/bin/env bash
#SBATCH --job-name=shahed_int8_quality
#SBATCH --account=es_es
#SBATCH --partition=gpu1
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=log/int8-quality-%j.out
#SBATCH --error=log/int8-quality-%j.err

set -Eeuo pipefail
ROOT_DIR="${SLURM_SUBMIT_DIR}"
cd "${ROOT_DIR}"
module load "${CUDA_MODULE:-devel/cuda/12.8}" 2>/dev/null || \
  echo "[INT8_QUALITY_SLURM pid=$$] WARN CUDA module unavailable; using Pixi CUDA libraries"
export SIM_USE_GPU=1
export SIM_CPU_THREADS="${SIM_CPU_THREADS:-4}"
export SIM_BLAS_THREADS="${SIM_BLAS_THREADS:-2}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

run_id="${SLURM_JOB_ID}"
output="${ROOT_DIR}/results/int8_quality_${run_id}"
calibration="${ROOT_DIR}/datasets/int8_calibration"
engine_dir="${output}/engines"
mkdir -p "${output}/runs" "${engine_dir}" "${ROOT_DIR}/log"

cleanup() {
  local code=$?
  jobs -pr | xargs -r kill -TERM 2>/dev/null || true
  echo "[INT8_QUALITY_SLURM pid=$$] cleanup exit=${code}"
}
trap cleanup EXIT INT TERM

echo "[INT8_QUALITY_SLURM pid=$$] output=${output}"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv

calibration_videos=(
  "${ROOT_DIR}/recordings/tracking_suite_152922/case_02_max_left_turn_325/intercept_rgb.mp4"
  "${ROOT_DIR}/recordings/tracking_suite_152922/case_03_maximum_s_turn_350/intercept_rgb.mp4"
  "${ROOT_DIR}/recordings/tracking_suite_152922/case_04_high_speed_long_arc_450/intercept_rgb.mp4"
  "${ROOT_DIR}/recordings/tracking_suite_152922/case_05_climbing_tight_turn_400/intercept_rgb.mp4"
  "${ROOT_DIR}/recordings/tracking_suite_152922/case_06_rear_chase_after_center_300/intercept_rgb.mp4"
  "${ROOT_DIR}/recordings/tracking_suite_152922/case_07_rear_chase_turn_after_pass_350/intercept_rgb.mp4"
)

srun --ntasks=1 --cpu-bind=cores bash scripts/native_exec.sh \
  python scripts/prepare_int8_calibration.py \
  --output "${calibration}" --images 360 "${calibration_videos[@]}"

srun --ntasks=1 --cpu-bind=cores bash scripts/native_exec.sh \
  python scripts/export_tensorrt_int8.py \
  --weights "${ROOT_DIR}/models/detector/shahed_full_best.pt" \
  --data "${calibration}/dataset.yaml" --output "${engine_dir}" \
  --sizes 640 960 1920

run_dirs=()
for size in 640 960 1920; do
  run_dir="${output}/runs/${size}_int8"
  run_dirs+=("${run_dir}")
  echo "[INT8_QUALITY_SLURM pid=$$] simulation size=${size} output=${run_dir}"
  srun --ntasks=1 --cpu-bind=cores bash scripts/native_exec.sh \
    python scripts/intercept_sim.py \
    --config "${ROOT_DIR}/configs/intercept.yaml" \
    --output "${run_dir}" \
    --yolo-model "${engine_dir}/shahed_yolo26n_p2_${size}_int8.engine" \
    --yolo-imgsz "${size}" --device 0 --timeout-sec 600
done

srun --ntasks=1 --cpu-bind=cores bash scripts/native_exec.sh \
  python scripts/summarize_int8_quality.py --output "${output}" "${run_dirs[@]}"
echo "[INT8_QUALITY_SLURM pid=$$] complete report=${output}/QUALITY_REPORT.md"
