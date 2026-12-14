#!/usr/bin/env bash
set -Eeuo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

if command -v colcon >/dev/null 2>&1; then
  exec colcon build --base-paths src/shahed_real_interfaces src/real_observer \
    --build-base build/real --install-base install/real --log-base log/colcon-real \
    --symlink-install --event-handlers console_direct+
fi

echo "[REAL_BUILD pid=$$] colcon unavailable; using deterministic two-package CMake build"
set +u
source "${CONDA_PREFIX}/local_setup.bash"
set -u
cmake -S src/shahed_real_interfaces -B build/real_interfaces \
  -DCMAKE_INSTALL_PREFIX="${ROOT_DIR}/install/real" -DCMAKE_BUILD_TYPE=Release
cmake --build build/real_interfaces --parallel "${SIM_CPU_THREADS:-4}"
cmake --install build/real_interfaces
export CMAKE_PREFIX_PATH="${ROOT_DIR}/install/real:${CMAKE_PREFIX_PATH:-}"
cmake -S src/real_observer -B build/real_observer \
  -DCMAKE_INSTALL_PREFIX="${ROOT_DIR}/install/real" -DCMAKE_BUILD_TYPE=Release
cmake --build build/real_observer --parallel "${SIM_CPU_THREADS:-4}"
ctest --test-dir build/real_observer --output-on-failure
cmake --install build/real_observer
