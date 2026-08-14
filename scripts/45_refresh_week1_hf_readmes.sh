#!/usr/bin/env bash
# Refresh only small Week-1 Hub metadata; never re-upload model artifacts.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${1:-$(cd "$SCRIPT_DIR/.." && pwd)}"
exec "$SCRIPT_DIR/44_upload_week1_hf.sh" "$PROJECT_ROOT" metadata
