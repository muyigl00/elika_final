#!/usr/bin/env bash
set -Eeuo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ "$(uname -m)" != "aarch64" ]]; then
  echo "[JETSON_PREPARE pid=$$] ERROR run this script on the target Jetson (aarch64)" >&2
  exit 2
fi
if [[ ! -r /etc/nv_tegra_release && ! -d /etc/nvidia-container-runtime ]]; then
  echo "[JETSON_PREPARE pid=$$] WARN JetPack marker not detected; continuing with installed TensorRT"
fi
exec bash "${ROOT_DIR}/scripts/build_tensorrt_fp16.sh" "$@"
