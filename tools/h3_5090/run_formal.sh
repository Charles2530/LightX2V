#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${ROOT}/.venv_h3_runtime/bin/python"
if [[ ! -x "${PYTHON}" ]]; then
  echo "missing local runtime: ${PYTHON}" >&2
  exit 2
fi
exec env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "${PYTHON}" "${ROOT}/tools/h3_5090/run_formal.py" "$@"
