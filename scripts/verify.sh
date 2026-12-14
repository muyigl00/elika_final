#!/usr/bin/env bash
set -Eeuo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT_DIR}/scripts/env.sh"
PIXI="${ROOT_DIR}/tools/pixi"
PIXI_PLATFORM_NAME="${PIXI_PLATFORM_NAME:-linux-64-cuda-12-8}"
pixi_run() { "${PIXI}" run --platform "${PIXI_PLATFORM_NAME}" "$@"; }
export ROS_LOG_DIR="$(mktemp -d /tmp/shahed_native_verify_ros.XXXXXX)"
trap 'case "${ROS_LOG_DIR}" in /tmp/shahed_native_verify_ros.*) rm -rf -- "${ROS_LOG_DIR}" ;; esac' EXIT
cd "${ROOT_DIR}"

test -x "${PIXI}"
test -d .pixi/envs/default
test ! -e runtime
test ! -e scripts/container.sh
test ! -e scripts/in_container.sh
if rg -n 'apptainer|singularity|\.sif|/workspace|/reference' \
  scripts run.sh pixi.toml --glob '!verify.sh'; then
  echo "[NATIVE_VERIFY pid=$$] ERROR container dependency found" >&2
  exit 1
fi
bash -n scripts/*.sh scripts/*.slurm run.sh
test -f requirements.txt
test -f PORTABILITY.md
pixi_run python -m compileall -q scripts tests
pixi_run python -m pytest -q tests
bash scripts/build_gazebo_service_client.sh
pixi_run python scripts/benchmark.py --dry-run --config configs/benchmark.yaml >/dev/null
pixi_run python scripts/intercept_sim.py --dry-run --config configs/intercept.yaml >/dev/null
pixi_run python -c 'from cv_bridge import CvBridge; import cv2, torch, ultralytics; from ultralytics import YOLO; m=YOLO("models/detector/shahed_full_best.pt"); assert "shahed" in m.names.values(); assert 4 in m.model.stride.tolist(); print("runtime-ok", torch.__version__, torch.version.cuda, ultralytics.__version__, cv2.__version__)'
pixi_run python -c 'import json, onnx; p="models/deployment/shahed_yolo26n_p2_640.onnx"; m=onnx.load(p); onnx.checker.check_model(m); d=json.load(open(p.replace(".onnx", ".json"))); assert d["input_size"] == [640, 640] and d["strides"][0] == 4.0; print("onnx-ok", d["onnx_sha256"])'
pixi_run ros2 pkg prefix ros_gz_bridge
pixi_run gz sim --versions
(cd models && sha256sum -c CHECKSUMS.sha256)
echo "[NATIVE_VERIFY pid=$$] OK containerless static verification; no simulation started"
