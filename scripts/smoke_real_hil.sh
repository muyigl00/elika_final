#!/usr/bin/env bash
set -Eeuo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
recording="${1:?usage: smoke_real_hil.sh /path/to/intercept_recording}"
start_frame="${HIL_START_FRAME:-0}"
require_vision="${HIL_REQUIRE_VISION:-0}"
replay_rate=1
[[ "${require_vision}" == 1 ]] && replay_rate=0.25
[[ -f "${recording}/frames.jsonl" && -f "${recording}/intercept_rgb.mp4" ]] || {
  echo "[REAL_HIL_SMOKE pid=$$] ERROR invalid recording=${recording}" >&2
  exit 2
}
source "${ROOT_DIR}/scripts/env.sh"
set +u
source "${ROOT_DIR}/install/real/share/shahed_real_interfaces/local_setup.bash"
source "${ROOT_DIR}/install/real/share/shahed_real_observer/local_setup.bash"
set -u
export ROS_LOG_DIR="$(mktemp -d /tmp/shahed_real_hil_ros.XXXXXX)"
processes=()
report_file="$(mktemp /tmp/shahed_real_hil_report.XXXXXX)"
cleanup() {
  for pid in "${processes[@]}"; do kill -TERM "${pid}" 2>/dev/null || true; done
  for pid in "${processes[@]}"; do wait "${pid}" 2>/dev/null || true; done
  rm -f -- "${report_file}"
}
trap cleanup EXIT INT TERM

"${ROOT_DIR}/install/real/lib/shahed_real_observer/observer_node" \
  --ros-args --params-file "${ROOT_DIR}/configs/real/observer.yaml" &
processes+=("$!")
"${ROOT_DIR}/install/real/lib/shahed_real_observer/onnx_detector_node" \
  --ros-args -p model_path:="${ROOT_DIR}/models/deployment/shahed_yolo26n_p2_640.onnx" \
  -p backend:=opencv_cpu &
processes+=("$!")
sleep 2
python "${ROOT_DIR}/scripts/real/replay_simulation.py" "${recording}" \
  --rate "${replay_rate}" --start-frame "${start_frame}" --max-frames 90 &
processes+=("$!")
sleep 0.5
for _attempt in $(seq 1 20); do
  timeout 5 ros2 topic echo /shahed/tracking_report \
    shahed_real_interfaces/msg/TrackingReport --once >"${report_file}"
  if [[ "${require_vision}" != 1 ]] || rg -q '^mode: VISION$' "${report_file}"; then
    break
  fi
  sleep 0.1
done
cat "${report_file}"
if [[ "${require_vision}" == 1 ]]; then
  rg -q '^mode: VISION$' "${report_file}" || {
    echo "[REAL_HIL_SMOKE pid=$$] ERROR YOLO camera handoff was not reached" >&2
    exit 4
  }
  rg -q '^detection_fresh: true$' "${report_file}" || {
    echo "[REAL_HIL_SMOKE pid=$$] ERROR vision handoff has no fresh detection" >&2
    exit 5
  }
else
  rg -q 'track_valid: true' "${report_file}" || {
    echo "[REAL_HIL_SMOKE pid=$$] ERROR replay did not produce a valid radar track" >&2
    exit 3
  }
fi
wait "${processes[2]}"
echo "[REAL_HIL_SMOKE pid=$$] OK simulation replay reached passive ROS observer"
