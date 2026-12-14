#!/usr/bin/env bash
set -u
set -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FAILED=0
VERIFY_TMP="$(mktemp -d /tmp/elika_repo_verify.XXXXXX)"
export PYTHONPYCACHEPREFIX="${VERIFY_TMP}/pycache"
trap 'case "${VERIFY_TMP}" in /tmp/elika_repo_verify.*) rm -rf -- "${VERIFY_TMP}" ;; esac' EXIT

while IFS= read -r script; do
  if ! bash -n "${script}"; then
    printf '[REPO_VERIFY][ERROR] shell syntax: %s\n' "${script}" >&2
    FAILED=1
  fi
done < <(find "${ROOT_DIR}" -type f -name '*.sh' -not -path '*/.pixi/*' -not -path '*/.venv/*' | sort)

if command -v python3 >/dev/null 2>&1; then
  while IFS= read -r source; do
    if ! python3 -m py_compile "${source}"; then
      printf '[REPO_VERIFY][ERROR] Python syntax: %s\n' "${source}" >&2
      FAILED=1
    fi
  done < <(find "${ROOT_DIR}" -type f -name '*.py' -not -path '*/.pixi/*' -not -path '*/.venv/*' | sort)
else
  printf '[REPO_VERIFY][WARN] python3 missing; Python syntax not checked\n' >&2
fi

(cd "${ROOT_DIR}/deploy/firefly" && sha256sum -c CHECKSUMS.sha256) || FAILED=1

if find "${ROOT_DIR}" -type f -size +95M -print -quit | grep -q .; then
  printf '[REPO_VERIFY][ERROR] file larger than 95 MB found\n' >&2
  find "${ROOT_DIR}" -type f -size +95M -printf '%p %s bytes\n' >&2
  FAILED=1
fi

if [[ "${FAILED}" -ne 0 ]]; then
  printf '[REPO_VERIFY][ERROR] validation failed\n' >&2
  exit 1
fi
printf '[REPO_VERIFY] complete\n'
