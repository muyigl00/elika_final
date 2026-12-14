#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
PIXI="${PROJECT_DIR}/tools/pixi"

if [[ ! -x "${PIXI}" || ! -d "${PROJECT_DIR}/.pixi/envs/default" ]]; then
  echo "[NATIVE_EXEC pid=$$] ERROR environment missing; run: bash scripts/setup.sh" >&2
  exit 2
fi

if [[ "${SIM_USE_GPU:-1}" == "1" ]]; then
  command -v nvidia-smi >/dev/null 2>&1 || {
    echo "[NATIVE_EXEC pid=$$] ERROR GPU mode requested but nvidia-smi is unavailable" >&2
    exit 3
  }
  unset LIBGL_ALWAYS_SOFTWARE EGL_PLATFORM MESA_LOADER_DRIVER_OVERRIDE
  export __GLX_VENDOR_LIBRARY_NAME=nvidia
else
  export LIBGL_ALWAYS_SOFTWARE=1
  export EGL_PLATFORM=surfaceless
  export GALLIUM_DRIVER=llvmpipe
fi

cd "${PROJECT_DIR}"
exec "${PIXI}" run --platform "${PIXI_PLATFORM_NAME:-linux-64-cuda-12-8}" "$@"
