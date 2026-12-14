#!/usr/bin/env bash
set -Eeuo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PIXI="${ROOT_DIR}/tools/pixi-macos"
PIXI_VERSION="${PIXI_VERSION:-0.83.0}"
SETUP_TMP="$(mktemp -d "${TMPDIR:-/tmp}/shahed_macos_setup.XXXXXX")"

cleanup() { rm -rf -- "${SETUP_TMP}"; }
trap cleanup EXIT
trap 'code=$?; echo "[MACOS_SETUP pid=$$] ERROR line=${LINENO} exit=${code} command=${BASH_COMMAND}" >&2; exit "${code}"' ERR

[[ "$(uname -s)" == "Darwin" ]] || {
  echo "[MACOS_SETUP pid=$$] ERROR this setup is for macOS" >&2
  exit 2
}
[[ "$(uname -m)" == "arm64" ]] || {
  echo "[MACOS_SETUP pid=$$] ERROR Apple Silicon is required; Intel Macs have no PyTorch MPS backend" >&2
  exit 2
}
command -v xcode-select >/dev/null 2>&1 && xcode-select -p >/dev/null 2>&1 || {
  echo "[MACOS_SETUP pid=$$] ERROR install the Xcode command-line tools first: xcode-select --install" >&2
  exit 2
}

if [[ ! -x "${PIXI}" ]]; then
  echo "[MACOS_SETUP pid=$$] downloading project-local Pixi ${PIXI_VERSION}"
  mkdir -p "${ROOT_DIR}/tools"
  curl -fL --retry 2 -o "${SETUP_TMP}/pixi.tar.gz" \
    "https://github.com/prefix-dev/pixi/releases/download/v${PIXI_VERSION}/pixi-aarch64-apple-darwin.tar.gz"
  tar -xzf "${SETUP_TMP}/pixi.tar.gz" -C "${SETUP_TMP}"
  install -m 0755 "${SETUP_TMP}/pixi" "${PIXI}"
fi

cd "${ROOT_DIR}"
echo "[MACOS_SETUP pid=$$] installing one macOS Pixi environment"
"${PIXI}" install --manifest-path "${ROOT_DIR}/macos/pixi.toml"
bash "${ROOT_DIR}/scripts/verify_macos.sh"
echo "[MACOS_SETUP pid=$$] complete"
echo "[MACOS_SETUP pid=$$] replay: bash scripts/run_macos_pipeline.sh --source /path/to/4k.mp4 --quick"
echo "[MACOS_SETUP pid=$$] simulation smoke test: bash scripts/run_macos_sim.sh configs/benchmark.yaml --smoke"
