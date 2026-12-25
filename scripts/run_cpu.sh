#!/usr/bin/env bash
set -euo pipefail
source tools/setup.sh
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export EXP_ROOT="$PWD"
export HF_HOME="$PWD/.cache/huggingface"
export PYTHONPATH="$PWD/.deps"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec tools/mlenv/bin/python -u scripts/run_eval.py --cpu
