#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
if [[ "$(uname -s)" == "Darwin" ]]; then
  PIXI="${PROJECT_DIR}/tools/pixi-macos"
  pixi_arguments=(run --manifest-path "${PROJECT_DIR}/macos/pixi.toml")
  lock_file="${PROJECT_DIR}/macos/pixi.lock"
else
  PIXI="${PROJECT_DIR}/tools/pixi"
  PIXI_PLATFORM_NAME="${PIXI_PLATFORM_NAME:-linux-64-cuda-12-8}"
  pixi_arguments=(run --platform "${PIXI_PLATFORM_NAME}")
  lock_file="${PROJECT_DIR}/pixi.lock"
fi
source_file="${PROJECT_DIR}/scripts/gazebo_service_client.cc"
binary="${PROJECT_DIR}/.cache/bin/gazebo_service_client"
mkdir -p "${PROJECT_DIR}/.cache/bin"

if [[ -x "${binary}" && "${binary}" -nt "${source_file}" \
      && ( ! -f "${lock_file}" || "${binary}" -nt "${lock_file}" ) ]]; then
  exit 0
fi

"${PIXI}" "${pixi_arguments[@]}" bash -c '
  set -Eeuo pipefail
  source_file="$1"
  binary="$2"
  read -r -a compile_flags <<< "$(pkg-config --cflags gz-transport13 gz-msgs10)"
  read -r -a link_flags <<< "$(pkg-config --libs gz-transport13 gz-msgs10)"
  temporary="${binary}.$$"
  trap '\''rm -f -- "${temporary}"'\'' EXIT
  c++ -O2 -Wall -Wextra "${compile_flags[@]}" "${source_file}" -o "${temporary}" "${link_flags[@]}"
  mv -- "${temporary}" "${binary}"
' native_client_build "${source_file}" "${binary}"
