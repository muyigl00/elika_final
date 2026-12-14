#!/usr/bin/env bash
set -u
set -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
FAILED=0

check_command() {
  if command -v "$1" >/dev/null 2>&1; then
    printf '[FIREFLY_VERIFY][OK] command=%s\n' "$1"
  else
    printf '[FIREFLY_VERIFY][MISSING] command=%s\n' "$1" >&2
    FAILED=1
  fi
}

printf '[FIREFLY_VERIFY] architecture=%s kernel=%s\n' "$(uname -m)" "$(uname -r)"
[[ "$(uname -m)" == "aarch64" ]] || printf '[FIREFLY_VERIFY][WARN] expected aarch64 board\n' >&2
for command_name in cmake c++ pkg-config sha256sum; do check_command "${command_name}"; done
if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists opencv4; then
  printf '[FIREFLY_VERIFY][OK] opencv=%s\n' "$(pkg-config --modversion opencv4)"
else
  printf '[FIREFLY_VERIFY][MISSING] OpenCV development files\n' >&2
  FAILED=1
fi

if [[ -e /dev/rknpu ]]; then
  printf '[FIREFLY_VERIFY][OK] device=/dev/rknpu\n'
else
  printf '[FIREFLY_VERIFY][WARN] /dev/rknpu not found; inspect Firefly NPU driver\n' >&2
fi

if ldconfig -p 2>/dev/null | grep -q 'librknnrt.so'; then
  printf '[FIREFLY_VERIFY][OK] librknnrt.so is registered\n'
else
  printf '[FIREFLY_VERIFY][WARN] librknnrt.so not in ldconfig cache; RKNN_SDK_ROOT may be needed\n' >&2
fi

(cd "${ROOT_DIR}/deploy/firefly" && sha256sum -c CHECKSUMS.sha256) || FAILED=1
if [[ "${FAILED}" -ne 0 ]]; then
  printf '[FIREFLY_VERIFY][ERROR] prerequisites or checksums failed\n' >&2
  exit 1
fi
printf '[FIREFLY_VERIFY] complete\n'
