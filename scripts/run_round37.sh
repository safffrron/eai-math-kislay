#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p experiments/rounds/r37_hart_checkpoint/revision2/logs
"${ROUND37_PYTHON:-python}" scripts/158_run_round37.py "$@" \
  2>&1 | tee -a experiments/rounds/r37_hart_checkpoint/revision2/logs/runner.log
