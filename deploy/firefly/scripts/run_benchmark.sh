#!/usr/bin/env bash
set -u
set -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SIZE="${1:-640}"
RUNS="${RUNS:-100}"
WARMUP="${WARMUP:-10}"

case "${SIZE}" in
  640|960) ;;
  *) printf '[FIREFLY_RUN][ERROR] size must be 640 or 960\n' >&2; exit 2 ;;
esac

BINARY="${ROOT_DIR}/deploy/firefly/build/elika_rknn_benchmark"
MODEL="${ROOT_DIR}/deploy/firefly/models/shahed_yolo26n_p2_${SIZE}_int8.rknn"
IMAGE="${IMAGE:-${ROOT_DIR}/deploy/firefly/assets/sample.jpg}"

[[ -x "${BINARY}" ]] || {
  printf '[FIREFLY_RUN][ERROR] binary missing; run build_on_board.sh first\n' >&2
  exit 1
}
[[ -f "${MODEL}" ]] || { printf '[FIREFLY_RUN][ERROR] model missing: %s\n' "${MODEL}" >&2; exit 1; }
[[ -f "${IMAGE}" ]] || { printf '[FIREFLY_RUN][ERROR] image missing: %s\n' "${IMAGE}" >&2; exit 1; }

exec "${BINARY}" --model "${MODEL}" --image "${IMAGE}" \
  --runs "${RUNS}" --warmup "${WARMUP}" --threshold "${THRESHOLD:-0.25}" \
  --target-class "${TARGET_CLASS:-2}"
