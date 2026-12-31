#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-quick}
case "$mode" in quick|full) ;; *) echo "Usage: bash transfer.sh [quick|full] [workers]"; exit 2;; esac
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out="results/010-$mode"
.venv-fem/bin/python -c "import numpy" || .venv-fem/bin/python -m pip install numpy
.venv-fem/bin/python fem/offaxis.py "$out" "$mode"
.venv/bin/python exp006/transfer.py "$out" "${2:-2}"
