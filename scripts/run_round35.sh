#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
unset CUDA_VISIBLE_DEVICES
mkdir -p experiments/rounds/r35_paired_state_frontier/logs
"${ROUND35_PYTHON:-python}" scripts/144_run_round35.py "$@" 2>&1 | tee -a experiments/rounds/r35_paired_state_frontier/logs/runner.log
