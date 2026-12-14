#!/usr/bin/env bash
#SBATCH --job-name=shahed_pre_threads
#SBATCH --account=es_es
#SBATCH --partition=gpu1
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=log/preprocessing-threads-%j.out
#SBATCH --error=log/preprocessing-threads-%j.err

set -Eeuo pipefail
ROOT_DIR="${SLURM_SUBMIT_DIR}"
cd "${ROOT_DIR}"
mkdir -p log results
output="${ROOT_DIR}/results/preprocessing_threads_${SLURM_JOB_ID}"
echo "[PREPROCESS_THREADS pid=$$] job=${SLURM_JOB_ID} cpus=${SLURM_CPUS_PER_TASK} output=${output}"
exec srun --ntasks=1 --cpu-bind=cores \
  .pixi/envs/default/bin/python scripts/benchmark_preprocessing_threads.py \
  --threads 0,1,2,4,8 --frames "${PREPROCESS_FRAMES:-60}" \
  --warmup "${PREPROCESS_WARMUP:-10}" --output "${output}" "$@"
