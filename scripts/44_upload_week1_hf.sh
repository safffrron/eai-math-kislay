#!/usr/bin/env bash
# Upload both Week-1 artifacts and their runnable code to four public HF repos.
set -euo pipefail

PROJECT_ROOT="${1:?usage: upload_week1_hf.sh <eai-project-root> [cs6013-root]}"
ENROLLMENT="25M2111"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -d "$SCRIPT_DIR/$ENROLLMENT/Week01" ]]; then
  DEFAULT_CS_ROOT="$SCRIPT_DIR"
else
  DEFAULT_CS_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
fi
CS_ROOT="${2:-$DEFAULT_CS_ROOT}"
WEEK_ROOT="$CS_ROOT/$ENROLLMENT/Week01"
B20_ART="$PROJECT_ROOT/checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz"
C40_ART="$PROJECT_ROOT/checkpoints/week01_track1_40_block64.pt"
C40_REPORT="$PROJECT_ROOT/checkpoints/r14_short_c_block64_activation/block_adaptive_report.json"

for required in \
  "$B20_ART" "${B20_ART}.json" "${B20_ART}.keep_ids.json" \
  "$C40_ART" "${C40_ART}.json" "$C40_REPORT"; do
  if [[ ! -f "$required" ]]; then
    echo "missing required upload input: $required" >&2
    exit 1
  fi
done

make_public_repo() {
  local repo="$1"
  hf repo create "$repo" --exist-ok
  python -c 'import sys; from huggingface_hub import HfApi; HfApi().update_repo_settings(sys.argv[1], private=False)' "$repo"
}

upload_code() {
  local repo="$1" submission="$2"
  hf upload "$repo" "$submission/README.md" README.md
  hf upload "$repo" "$submission/code.py" code.py
  hf upload "$repo" "$submission/pyproject.toml" pyproject.toml
  hf upload "$repo" "$submission/src" src
  hf upload "$repo" "$submission/configs" configs
  if [[ -f "$submission/CUDA_ACCELERATION.md" ]]; then
    hf upload "$repo" "$submission/CUDA_ACCELERATION.md" CUDA_ACCELERATION.md
  fi
}

for track in 1 2; do
  repo="safffrron/${ENROLLMENT}-Week01-Track${track}-20-Submission01"
  submission="$WEEK_ROOT/Track${track}_20/Submission01"
  make_public_repo "$repo"
  upload_code "$repo" "$submission"
  hf upload "$repo" "$B20_ART" r13_short_b_m3l4a8e8_body_token_zlib.ptz
  hf upload "$repo" "${B20_ART}.json" r13_short_b_m3l4a8e8_body_token_zlib.ptz.json
  hf upload "$repo" "${B20_ART}.keep_ids.json" r13_short_b_m3l4a8e8_body_token_zlib.ptz.keep_ids.json
done

for track in 1 2; do
  repo="safffrron/${ENROLLMENT}-Week01-Track${track}-40-Submission01"
  submission="$WEEK_ROOT/Track${track}_40/Submission01"
  remote_artifact="week01_track${track}_40_block64.pt"
  make_public_repo "$repo"
  upload_code "$repo" "$submission"
  hf upload "$repo" "$C40_ART" "$remote_artifact"
  hf upload "$repo" "${C40_ART}.json" "${remote_artifact}.json"
  hf upload "$repo" "$C40_REPORT" block_adaptive_report.json
done

sha256sum "$B20_ART" "$C40_ART"
echo "Uploaded four public Week-1 Hugging Face repositories with code.py and src/eaimath."
