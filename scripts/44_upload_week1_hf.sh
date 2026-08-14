#!/usr/bin/env bash
# Upload both Week-1 artifacts and runnable code from eai-math-kislay alone.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${1:-$(cd "$SCRIPT_DIR/.." && pwd)}"
ENROLLMENT="25M2111"
B20_ART="$PROJECT_ROOT/checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz"
C40_ART="$PROJECT_ROOT/checkpoints/week01_track1_40_block64.pt"
C40_REPORT="$PROJECT_ROOT/checkpoints/r14_short_c_block64_activation/block_adaptive_report.json"
SOURCE20="$PROJECT_ROOT/submissions/week01_track1_20"
SOURCE40="$PROJECT_ROOT/submissions/week01_track1_40"
STAGE_ROOT="$(mktemp -d)"

cleanup() {
  if [[ -n "$STAGE_ROOT" && -d "$STAGE_ROOT" ]]; then
    rm -rf "$STAGE_ROOT"
  fi
}
trap cleanup EXIT

for required in \
  "$B20_ART" "${B20_ART}.json" "${B20_ART}.keep_ids.json" \
  "$C40_ART" "${C40_ART}.json" "$C40_REPORT" \
  "$SOURCE20/code.py" "$SOURCE40/code.py"; do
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

prepare_metadata() {
  local source="$1" track="$2" target="$3"
  local stage="$STAGE_ROOT/Track${track}_${target}"
  mkdir -p "$stage"
  cp "$source/README.md" "$stage/README.md"
  cp "$source/code.py" "$stage/code.py"
  cp "$source/pyproject.toml" "$stage/pyproject.toml"
  cp -R "$source/configs" "$stage/configs"
  if [[ "$track" == "2" ]]; then
    python -c '
import pathlib, sys
root = pathlib.Path(sys.argv[1])
for path in root.rglob("*"):
    if path.is_file():
        text = path.read_text()
        text = text.replace("Track-1", "Track-2").replace("Track 1", "Track 2")
        text = text.replace("Track1", "Track2").replace("track1", "track2")
        path.write_text(text)
' "$stage"
    cp "$PROJECT_ROOT/submissions/track2/CUDA_ACCELERATION_${target}.md" \
      "$stage/CUDA_ACCELERATION.md"
    python -c '
import pathlib, sys
path = pathlib.Path(sys.argv[1])
path.write_text(path.read_text() + "\n## CUDA acceleration\n\nSee `CUDA_ACCELERATION.md` for the direct packed-kernel execution path.\n")
' "$stage/README.md"
  fi
  printf '%s\n' "$stage"
}

upload_code() {
  local repo="$1" metadata="$2"
  hf upload "$repo" "$metadata/README.md" README.md
  hf upload "$repo" "$metadata/code.py" code.py
  hf upload "$repo" "$metadata/pyproject.toml" pyproject.toml
  hf upload "$repo" "$PROJECT_ROOT/src" src
  hf upload "$repo" "$metadata/configs" configs
  if [[ -f "$metadata/CUDA_ACCELERATION.md" ]]; then
    hf upload "$repo" "$metadata/CUDA_ACCELERATION.md" CUDA_ACCELERATION.md
  fi
}

for track in 1 2; do
  repo="safffrron/${ENROLLMENT}-Week01-Track${track}-20-Submission01"
  metadata="$(prepare_metadata "$SOURCE20" "$track" 20)"
  make_public_repo "$repo"
  upload_code "$repo" "$metadata"
  hf upload "$repo" "$B20_ART" r13_short_b_m3l4a8e8_body_token_zlib.ptz
  hf upload "$repo" "${B20_ART}.json" r13_short_b_m3l4a8e8_body_token_zlib.ptz.json
  hf upload "$repo" "${B20_ART}.keep_ids.json" r13_short_b_m3l4a8e8_body_token_zlib.ptz.keep_ids.json
done

for track in 1 2; do
  repo="safffrron/${ENROLLMENT}-Week01-Track${track}-40-Submission01"
  metadata="$(prepare_metadata "$SOURCE40" "$track" 40)"
  remote_artifact="week01_track${track}_40_block64.pt"
  make_public_repo "$repo"
  upload_code "$repo" "$metadata"
  hf upload "$repo" "$C40_ART" "$remote_artifact"
  hf upload "$repo" "${C40_ART}.json" "${remote_artifact}.json"
  hf upload "$repo" "$C40_REPORT" block_adaptive_report.json
done

sha256sum "$B20_ART" "$C40_ART"
echo "Uploaded four public Week-1 Hugging Face repositories from $PROJECT_ROOT."
