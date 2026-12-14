#!/usr/bin/env bash
set -Eeuo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ONNX_MODEL="${1:-${ROOT_DIR}/models/deployment/shahed_yolo26n_p2_640.onnx}"
ENGINE_FILE="${2:-${ROOT_DIR}/models/deployment/shahed_yolo26n_p2_640_fp16.engine}"
WORKSPACE_MIB="${TRT_WORKSPACE_MIB:-2048}"

trap 'code=$?; echo "[TENSORRT_BUILD pid=$$] ERROR line=${LINENO} exit=${code} command=${BASH_COMMAND}" >&2; exit "${code}"' ERR

if [[ ! -f "${ONNX_MODEL}" ]]; then
  echo "[TENSORRT_BUILD pid=$$] ERROR ONNX model missing: ${ONNX_MODEL}" >&2
  exit 2
fi
TRTEXEC="${TRTEXEC:-}"
if [[ -z "${TRTEXEC}" ]]; then
  TRTEXEC="$(command -v trtexec || true)"
fi
if [[ -z "${TRTEXEC}" && -x /usr/src/tensorrt/bin/trtexec ]]; then
  TRTEXEC=/usr/src/tensorrt/bin/trtexec
fi
if [[ -z "${TRTEXEC}" || ! -x "${TRTEXEC}" ]]; then
  echo "[TENSORRT_BUILD pid=$$] ERROR trtexec not found; install the TensorRT version supplied by JetPack" >&2
  exit 3
fi
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true
mkdir -p "$(dirname -- "${ENGINE_FILE}")"

workspace_flag="--workspace=${WORKSPACE_MIB}"
if "${TRTEXEC}" --help 2>&1 | grep -q -- '--memPoolSize'; then
  workspace_flag="--memPoolSize=workspace:${WORKSPACE_MIB}"
fi
log_file="${ENGINE_FILE%.engine}.trtexec.log"
timing_cache="${ENGINE_FILE%.engine}.timing.cache"
times_file="${ENGINE_FILE%.engine}.times.json"

echo "[TENSORRT_BUILD pid=$$] WARNING engine is specific to this platform, TensorRT version and GPU"
echo "[TENSORRT_BUILD pid=$$] onnx=${ONNX_MODEL} engine=${ENGINE_FILE} precision=FP16"
"${TRTEXEC}" \
  --onnx="${ONNX_MODEL}" \
  --saveEngine="${ENGINE_FILE}" \
  --fp16 \
  "${workspace_flag}" \
  --timingCacheFile="${timing_cache}" \
  --warmUp=500 \
  --duration=3 \
  --useCudaGraph \
  --exportTimes="${times_file}" 2>&1 | tee "${log_file}"

test -s "${ENGINE_FILE}"
echo "[TENSORRT_BUILD pid=$$] OK engine=${ENGINE_FILE}"
