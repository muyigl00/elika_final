#!/usr/bin/env bash
set -Eeuo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT_DIR}/scripts/env.sh"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
output="${1:-${ROOT_DIR}/recordings/real_${stamp}}"
mkdir -p "$(dirname -- "${output}")"
exec "${ROOT_DIR}/tools/pixi" run --platform linux-64-cuda-12-8 \
  ros2 bag record -o "${output}" \
  /camera/image_raw /camera/camera_info /camera/gimbal_rpy \
  /radar/target_odometry /vehicle/odometry /shahed/detection \
  /shahed/tracking_report /diagnostics
