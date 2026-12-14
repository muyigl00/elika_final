#!/usr/bin/env bash
#SBATCH --job-name=cam3576_projection
#SBATCH --account=es_es
#SBATCH --partition=gpu1
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=log/cam3576-projection-%j.out
#SBATCH --error=log/cam3576-projection-%j.err

set -Eeuo pipefail
ROOT_DIR="${SLURM_SUBMIT_DIR}"
cd "${ROOT_DIR}"
module load "${CUDA_MODULE:-devel/cuda/12.8}" 2>/dev/null || \
  echo "[CAM3576_PROJECTION pid=$$] WARN CUDA module unavailable; using Pixi CUDA libraries"
export SIM_USE_GPU=1
# Use the four A72-class cores for compute and leave the four A53-class cores
# available for camera I/O, ROS and supervision. Tiny Kalman matrices are much
# faster with single-thread BLAS; multi-thread startup dominated the operation.
export SIM_CPU_THREADS=4
export SIM_BLAS_THREADS=1
run_id="${SLURM_JOB_ID}"
output="${ROOT_DIR}/results/cam3576_projection_${run_id}"
source_file="${PIPELINE_SOURCE:-${ROOT_DIR}/recordings/tracking_suite_152922/case_01_max_right_turn_300/intercept_rgb.mp4}"
frames="${PIPELINE_FRAMES:-300}"
mkdir -p "${ROOT_DIR}/results" "${ROOT_DIR}/log"
echo "[CAM3576_PROJECTION pid=$$] 8_cpu_cores_reserved 4_big_cores_compute 1_blas_thread 8G_ram 6_TOPS_INT8_projection"
echo "[CAM3576_PROJECTION pid=$$] source=${source_file} output=${output} frames=${frames}"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
srun --ntasks=1 --cpu-bind=cores bash scripts/native_exec.sh \
  python scripts/pipeline_performance.py \
  --source "${source_file}" --config configs/intercept.yaml \
  --output "${output}" --frames "${frames}" --modes realtime \
  --profiles 640_fp16_30hz,960_fp16_30hz,1920_fp16_30hz_stress "$@"
srun --ntasks=1 --cpu-bind=cores bash scripts/native_exec.sh \
  python scripts/analyze_cam3576_projection.py "${output}/result.json" --ram-gb 8
echo "[CAM3576_PROJECTION pid=$$] complete output=${output}"
