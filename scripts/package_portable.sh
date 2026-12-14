#!/usr/bin/env bash
set -Eeuo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
default_archive="${ROOT_DIR}/results/elika_portable.tar.gz"
archive="${1:-${default_archive}}"
mkdir -p "$(dirname -- "${archive}")"
archive="$(cd -- "$(dirname -- "${archive}")" && pwd)/$(basename -- "${archive}")"

project_name="$(basename -- "${ROOT_DIR}")"
parent="$(dirname -- "${ROOT_DIR}")"
echo "[PACKAGE pid=$$] Creating ${archive}"
tar -C "${parent}" -czf "${archive}" \
  --exclude="${project_name}/.pixi" \
  --exclude="${project_name}/.cache" \
  --exclude="${project_name}/tools/pixi" \
  --exclude="${project_name}/recordings" \
  --exclude="${project_name}/log/*" \
  --exclude="${project_name}/results/*" \
  --exclude="${project_name}/.git" \
  --exclude='__pycache__' \
  "${project_name}"
(cd "$(dirname -- "${archive}")" && sha256sum "$(basename -- "${archive}")" > "$(basename -- "${archive}").sha256")
echo "[PACKAGE pid=$$] OK archive=${archive} checksum=${archive}.sha256"
