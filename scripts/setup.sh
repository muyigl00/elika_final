#!/usr/bin/env bash
set -Eeuo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PIXI="${ROOT_DIR}/tools/pixi"
PIXI_VERSION="${PIXI_VERSION:-0.83.0}"
SETUP_TMP="$(mktemp -d /tmp/shahed_native_setup.XXXXXX)"
export PIXI_CACHE_DIR="${PIXI_CACHE_DIR:-${ROOT_DIR}/.cache/pixi}"

cleanup() {
  case "${SETUP_TMP}" in /tmp/shahed_native_setup.*) rm -rf -- "${SETUP_TMP}" ;; esac
}
trap cleanup EXIT
trap 'code=$?; echo "[NATIVE_SETUP pid=$$] ERROR line=${LINENO} exit=${code} command=${BASH_COMMAND}" >&2; exit "${code}"' ERR

bash "${ROOT_DIR}/scripts/preflight.sh"

if [[ ! -x "${PIXI}" ]]; then
  echo "[NATIVE_SETUP pid=$$] Downloading project-local Pixi ${PIXI_VERSION}"
  mkdir -p "${ROOT_DIR}/tools"
  curl -fL --retry 2 -o "${SETUP_TMP}/pixi.tar.gz" \
    "https://github.com/prefix-dev/pixi/releases/download/v${PIXI_VERSION}/pixi-x86_64-unknown-linux-musl.tar.gz"
  tar -xzf "${SETUP_TMP}/pixi.tar.gz" -C "${SETUP_TMP}"
  install -m 0755 "${SETUP_TMP}/pixi" "${PIXI}"
fi

cd "${ROOT_DIR}"
mkdir -p "${PIXI_CACHE_DIR}"
echo "[NATIVE_SETUP pid=$$] Installing one locked native Pixi environment"
PIXI_PLATFORM_NAME="${PIXI_PLATFORM_NAME:-linux-64-cuda-12-8}"
if [[ -f pixi.lock ]]; then
  "${PIXI}" install --frozen --platform "${PIXI_PLATFORM_NAME}"
else
  "${PIXI}" install --platform "${PIXI_PLATFORM_NAME}"
fi
bash scripts/build_gazebo_service_client.sh
echo "[NATIVE_SETUP pid=$$] Complete: no container, SIF, venv or root access"
