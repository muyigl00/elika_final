#!/usr/bin/env bash
set -Eeuo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PIXI="${ROOT_DIR}/tools/pixi-macos"
MANIFEST="${ROOT_DIR}/macos/pixi.toml"

[[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]] || {
  echo "[MACOS_EXEC pid=$$] ERROR requires an Apple-Silicon Mac (Darwin arm64)" >&2
  exit 2
}
[[ -x "${PIXI}" ]] || {
  echo "[MACOS_EXEC pid=$$] ERROR environment missing; run: bash scripts/setup_macos.sh" >&2
  exit 2
}

export PROJECT_DIR="${ROOT_DIR}"
export XDG_CACHE_HOME="${ROOT_DIR}/.cache/macos"
export PIXI_CACHE_DIR="${PIXI_CACHE_DIR:-${XDG_CACHE_HOME}/pixi}"
export XDG_CONFIG_HOME="${ROOT_DIR}/.cache/macos/config"
export XDG_DATA_HOME="${ROOT_DIR}/.cache/macos/data"
export YOLO_CONFIG_DIR="${ROOT_DIR}/.cache/macos/ultralytics"
export ROS_HOME="${ROOT_DIR}/.cache/macos/ros"
export ROS_LOG_DIR="${ROOT_DIR}/log/ros-macos"
export GZ_HOMEDIR="${ROOT_DIR}/.cache/macos/gazebo"
export GZ_SIM_RESOURCE_PATH="${ROOT_DIR}/models:${GZ_SIM_RESOURCE_PATH:-}"
export ROS_AUTOMATIC_DISCOVERY_RANGE="SYSTEM_DEFAULT"
export RMW_IMPLEMENTATION="rmw_fastrtps_cpp"
export OMP_NUM_THREADS="${SIM_CPU_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${SIM_BLAS_THREADS:-2}"
export PYTORCH_ENABLE_MPS_FALLBACK="${PYTORCH_ENABLE_MPS_FALLBACK:-1}"
mkdir -p "${PIXI_CACHE_DIR}" "${YOLO_CONFIG_DIR}" "${ROS_LOG_DIR}" "${GZ_HOMEDIR}"

cd "${ROOT_DIR}"
exec "${PIXI}" run --manifest-path "${MANIFEST}" "$@"
