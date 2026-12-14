#!/usr/bin/env bash
set -u
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3.9}"
WHEEL_NAME="rknn_toolkit2-2.5.0-cp39-cp39-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
WHEEL_URL="https://raw.githubusercontent.com/airockchip/rknn-toolkit2/master/rknn-toolkit2/packages/x86_64/${WHEEL_NAME}"
WHEEL_SHA256="33b741e9a7defae9617ee64d3e67175bd0a64747be4214d0e640dbd30541a7f5"
WHEEL_PATH="${SCRIPT_DIR}/.cache/${WHEEL_NAME}"

fail() { printf '[RKNN_SETUP][ERROR] %s\n' "$*" >&2; exit 1; }
command -v "${PYTHON_BIN}" >/dev/null 2>&1 || fail "Python 3.9 is required by the RKNN Toolkit2 wheel"
command -v curl >/dev/null 2>&1 || fail "curl is required"
"${PYTHON_BIN}" -m venv "${SCRIPT_DIR}/.venv" || fail "venv creation failed"
"${SCRIPT_DIR}/.venv/bin/python" -m pip install --upgrade pip wheel || fail "pip bootstrap failed"
"${SCRIPT_DIR}/.venv/bin/pip" install -r "${SCRIPT_DIR}/requirements.txt" || fail "requirements failed"
mkdir -p "$(dirname "${WHEEL_PATH}")"
if [[ ! -s "${WHEEL_PATH}" ]]; then
  curl -fL --retry 2 -o "${WHEEL_PATH}" "${WHEEL_URL}" || fail "RKNN Toolkit2 download failed"
fi
printf '%s  %s\n' "${WHEEL_SHA256}" "${WHEEL_PATH}" | sha256sum -c - || fail "RKNN wheel checksum failed"
"${SCRIPT_DIR}/.venv/bin/pip" install --no-deps "${WHEEL_PATH}" || fail "RKNN Toolkit2 install failed"
"${SCRIPT_DIR}/.venv/bin/python" -c 'from rknn.api import RKNN; print("RKNN Toolkit2 import OK")' || fail "RKNN import failed"
printf '[RKNN_SETUP] complete activate=%s\n' "source ${SCRIPT_DIR}/.venv/bin/activate"
