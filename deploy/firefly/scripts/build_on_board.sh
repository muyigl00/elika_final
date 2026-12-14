#!/usr/bin/env bash
set -u
set -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
BUILD_DIR="${ROOT_DIR}/deploy/firefly/build"
SDK_ROOT="${RKNN_SDK_ROOT:-}"

fail() {
  printf '[FIREFLY_BUILD][ERROR] %s\n' "$*" >&2
  exit 1
}

command -v cmake >/dev/null 2>&1 || fail "cmake is missing"
command -v c++ >/dev/null 2>&1 || fail "C++ compiler is missing"
command -v pkg-config >/dev/null 2>&1 || fail "pkg-config is missing"
pkg-config --exists opencv4 || fail "OpenCV development package (opencv4.pc) is missing"

if [[ -z "${SDK_ROOT}" ]]; then
  for candidate in /usr /usr/local; do
    if [[ -f "${candidate}/include/rknn_api.h" ]]; then
      SDK_ROOT="${candidate}"
      break
    fi
  done
fi

if [[ -z "${SDK_ROOT}" ]]; then
  command -v git >/dev/null 2>&1 || fail "git is missing and RKNN_SDK_ROOT is unset"
  SDK_ROOT="${ROOT_DIR}/deploy/firefly/third_party/rknn-toolkit2"
  if [[ ! -d "${SDK_ROOT}/.git" ]]; then
    printf '[FIREFLY_BUILD] downloading official RKNN Toolkit2 runtime sources\n'
    git clone --depth 1 \
      https://github.com/airockchip/rknn-toolkit2.git "${SDK_ROOT}" || \
      fail "RKNN Toolkit2 download failed; provide RKNN_SDK_ROOT manually"
  fi
fi

cmake -S "${ROOT_DIR}/deploy/firefly" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Release -DRKNN_SDK_ROOT="${SDK_ROOT}" || \
  fail "CMake configuration failed"
cmake --build "${BUILD_DIR}" --parallel "${BUILD_JOBS:-4}" || fail "compilation failed"
printf '[FIREFLY_BUILD] complete binary=%s\n' "${BUILD_DIR}/elika_rknn_benchmark"
