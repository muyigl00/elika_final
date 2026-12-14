#!/usr/bin/env bash
set -Eeuo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
backend="${REAL_INFERENCE_BACKEND:-opencv_cpu}"
model="${REAL_ONNX_MODEL:-${ROOT_DIR}/models/deployment/shahed_yolo26n_p2_640.onnx}"
set +u
source "${ROOT_DIR}/install/real/share/shahed_real_interfaces/local_setup.bash"
source "${ROOT_DIR}/install/real/share/shahed_real_observer/local_setup.bash"
set -u
echo "[REAL_OBSERVER pid=$$] mode=PASSIVE backend=${backend} model=${model}"
echo "[REAL_OBSERVER pid=$$] actuator_output=DISABLED_NOT_IMPLEMENTED"
exec ros2 launch shahed_real_observer observer.launch.py \
  config:="${ROOT_DIR}/configs/real/observer.yaml" model:="${model}" backend:="${backend}" "$@"
