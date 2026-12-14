#!/usr/bin/env bash
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PROJECT_DIR
export XDG_CACHE_HOME="${PROJECT_DIR}/.cache"
export PIXI_CACHE_DIR="${PIXI_CACHE_DIR:-${XDG_CACHE_HOME}/pixi}"
export XDG_CONFIG_HOME="${PROJECT_DIR}/.cache/config"
export XDG_DATA_HOME="${PROJECT_DIR}/.cache/data"
export YOLO_CONFIG_DIR="${PROJECT_DIR}/.cache/ultralytics"
export ROS_HOME="${PROJECT_DIR}/.cache/ros"
export ROS_LOG_DIR="${PROJECT_DIR}/log/ros"
export GZ_HOMEDIR="${PROJECT_DIR}/.cache/gazebo"
export GZ_SIM_RESOURCE_PATH="${PROJECT_DIR}/models:${GZ_SIM_RESOURCE_PATH:-}"
# Prefer the C++ runtime shipped in the one Pixi environment.  Some cluster
# login-node shells otherwise inject /lib64/libstdc++.so.6 ahead of it, which
# is too old for the packaged OpenCV build (CXXABI_1.3.15).
export LD_LIBRARY_PATH="${PROJECT_DIR}/.pixi/envs/default/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export ROS_AUTOMATIC_DISCOVERY_RANGE="SYSTEM_DEFAULT"
export RMW_IMPLEMENTATION="rmw_fastrtps_cpp"
export OMP_NUM_THREADS="${SIM_CPU_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${SIM_BLAS_THREADS:-2}"
mkdir -p "${PIXI_CACHE_DIR}" "${YOLO_CONFIG_DIR}" "${ROS_LOG_DIR}" "${GZ_HOMEDIR}"
