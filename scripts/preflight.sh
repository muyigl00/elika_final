#!/usr/bin/env bash
set -Eeuo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
require_gpu=0
if [[ "${1:-}" == "--require-gpu" ]]; then require_gpu=1; shift; fi
if [[ $# -ne 0 ]]; then
  echo "Usage: $0 [--require-gpu]" >&2
  exit 2
fi

fail() { echo "[PREFLIGHT pid=$$] ERROR $*" >&2; exit 1; }
warn() { echo "[PREFLIGHT pid=$$] WARN $*" >&2; }

[[ "$(uname -s)" == Linux ]] || fail "this development runtime supports Linux only"
[[ "$(uname -m)" == x86_64 ]] || fail "full ROS/Gazebo environment requires x86_64; Jetson aarch64 uses only the exported ONNX/TensorRT deployment"
[[ -w "${ROOT_DIR}" ]] || fail "project directory is not writable: ${ROOT_DIR}"
for command_name in bash curl tar; do
  command -v "${command_name}" >/dev/null 2>&1 || fail "missing host command: ${command_name}"
done

available_kib=$(df -Pk "${ROOT_DIR}" | awk 'NR==2 {print $4}')
if [[ "${available_kib}" =~ ^[0-9]+$ ]] && (( available_kib < 8388608 )); then
  warn "less than 8 GiB free; first setup normally needs about 5 GiB plus recordings"
fi

if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)
  driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n1)
  echo "[PREFLIGHT pid=$$] GPU=${gpu_name} driver=${driver}"
elif (( require_gpu )); then
  fail "NVIDIA GPU/driver is not visible (nvidia-smi failed)"
else
  warn "NVIDIA GPU not visible now; setup can continue, but simulation requires a GPU allocation/driver"
fi

echo "[PREFLIGHT pid=$$] OK linux=x86_64 project=${ROOT_DIR}"
