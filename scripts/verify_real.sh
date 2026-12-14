#!/usr/bin/env bash
set -Eeuo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

bash -n scripts/*.sh scripts/real/*.sh 2>/dev/null || bash -n scripts/*.sh
python3 -m py_compile scripts/real/replay_simulation.py
test -f src/shahed_real_interfaces/msg/TargetDetection.msg
test -f src/shahed_real_interfaces/msg/TrackingReport.msg
test -f configs/real/observer.yaml
if rg -n 'mavros|offboard|cmd_vel|trajectory_setpoint|vehicle_command' \
    src/real_observer src/shahed_real_interfaces configs/real; then
  echo "[REAL_VERIFY pid=$$] ERROR actuator integration is forbidden in passive real scope" >&2
  exit 2
fi

compiler="${CXX:-g++}"
test_binary="$(mktemp /tmp/shahed_real_core_test.XXXXXX)"
trap 'rm -f -- "${test_binary}"' EXIT
"${compiler}" -std=c++17 -Wall -Wextra -Wpedantic \
  -Isrc/real_observer/include src/real_observer/src/observer_core.cpp \
  src/real_observer/tests/test_observer_core.cpp -o "${test_binary}"
"${test_binary}"
echo "[REAL_VERIFY pid=$$] OK passive core, interfaces and replay syntax"
