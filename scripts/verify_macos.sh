#!/usr/bin/env bash
set -Eeuo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -z "${CONDA_PREFIX:-}" ]]; then
  exec bash "${ROOT_DIR}/scripts/macos_exec.sh" bash "${BASH_SOURCE[0]}"
fi

cd "${ROOT_DIR}"
python -m compileall -q scripts tests
python -m pytest -q tests
python -c 'import cv2, torch, ultralytics; from ultralytics import YOLO; m=YOLO("models/detector/shahed_full_best.pt"); assert "shahed" in m.names.values(); print("mac-runtime-ok", torch.__version__, ultralytics.__version__, cv2.__version__, "mps=", torch.backends.mps.is_available())'
python -c 'import json, onnx; p="models/deployment/shahed_yolo26n_p2_640.onnx"; m=onnx.load(p); onnx.checker.check_model(m); d=json.load(open(p.replace(".onnx", ".json"))); assert d["strides"][0] == 4.0; print("onnx-ok", d["onnx_sha256"])'
ros2 pkg prefix ros_gz_bridge
gz sim --versions
