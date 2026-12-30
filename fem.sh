#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ ! -x .venv-fem/bin/python ]]; then
    "${PYTHON:-python3}" -m venv .venv-fem
fi
.venv-fem/bin/python -m pip install 'ngsolve==6.2.2608'
.venv-fem/bin/python fem/study.py "${@:-smoke}"
