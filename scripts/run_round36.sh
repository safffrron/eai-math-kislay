#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p experiments/rounds/r36_policy_architecture_frontier/logs
"${ROUND36_PYTHON:-python}" scripts/149_run_round36.py "$@" 2>&1 | tee -a experiments/rounds/r36_policy_architecture_frontier/logs/runner.log
