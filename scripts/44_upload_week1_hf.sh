#!/usr/bin/env bash
# Upload both Week-1 artifacts and runnable code from eai-math-kislay alone.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${1:-$(cd "$SCRIPT_DIR/.." && pwd)}"
MODE="${2:-full}"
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

if [[ "$MODE" != "full" && "$MODE" != "metadata" ]]; then
  echo "usage: $0 [project-root] [full|metadata]" >&2
  exit 2
fi

required_files=("$SOURCE20/code.py" "$SOURCE40/code.py")
if [[ "$MODE" == "full" ]]; then
  required_files+=(
    "$B20_ART" "${B20_ART}.json" "${B20_ART}.keep_ids.json"
    "$C40_ART" "${C40_ART}.json" "$C40_REPORT"
  )
fi
for required in "${required_files[@]}"; do
  if [[ ! -f "$required" ]]; then
    echo "missing required upload input: $required" >&2
    exit 1
  fi
done

make_public_repo() {
  local repo="$1"
  if hf repos --help >/dev/null 2>&1; then
    hf repos create "$repo" --exist-ok
  else
    # Compatibility with the Hugging Face CLI bundled on Pandu today.
    hf repo create "$repo" --exist-ok
  fi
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
  python -c '
import pathlib, shutil, sys
project, stage = map(pathlib.Path, sys.argv[1:])
shutil.copytree(
    project / "src" / "eaimath",
    stage / "src" / "eaimath",
    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info"),
)
' "$PROJECT_ROOT" "$stage"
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
target = sys.argv[2]
if target == "20":
    rationale = """This is byte-for-byte the same artifact as the corresponding Track 1 model.
Its packed W3/W4/W8 weight representation can be executed as weight-only WnA16
matrix multiplication without first materializing all BF16 weights. The compact
vocabulary also permits a gathered output projection over retained rows.
"""
else:
    rationale = """This is byte-for-byte the same artifact as the corresponding Track 1 model.
Its block selectors partition each matrix into dense fixed-width W4/W5/W6/W8
regions that can be grouped and dispatched to weight-only WnA16 CUDA kernels.
"""
path.write_text(
    path.read_text()
    + "\n## Track 2 CUDA rationale\n\n"
    + rationale
    + "`CUDA_ACCELERATION.md` documents applicable kernels, Qwen3.5 shape "
      "constraints, and the boundary between the submitted BF16 restoration "
      "path and the possible direct CUDA path. No unimplemented speedup is "
      "reported as measured.\n"
)
' "$stage/README.md" "$target"
  fi
  python -c '
import pathlib, sys
path = pathlib.Path(sys.argv[1])
frontmatter = """---
library_name: transformers
pipeline_tag: text-generation
tags:
- qwen3.5
- quantization
- cs6013
---

"""
path.write_text(frontmatter + path.read_text())
' "$stage/README.md"
  printf '%s\n' "$stage"
}

upload_code() {
  local repo="$1" metadata="$2"
  hf upload "$repo" "$metadata/README.md" README.md
  hf upload "$repo" "$metadata/code.py" code.py
  hf upload "$repo" "$metadata/pyproject.toml" pyproject.toml
  hf upload "$repo" "$metadata/src" src
  hf upload "$repo" "$metadata/configs" configs
  if [[ -f "$metadata/CUDA_ACCELERATION.md" ]]; then
    hf upload "$repo" "$metadata/CUDA_ACCELERATION.md" CUDA_ACCELERATION.md
  fi
}

remove_generated_hub_files() {
  local repo="$1"
  python -c '
import sys
from huggingface_hub import HfApi

api = HfApi()
repo = sys.argv[1]
files = api.list_repo_files(repo)
junk = [
    path for path in files
    if "/__pycache__/" in path
    or path.endswith(".pyc")
    or ".egg-info/" in path
]
if junk:
    api.delete_files(repo_id=repo, delete_patterns=junk)
    print(f"removed {len(junk)} generated Hub files from {repo}")
' "$repo"
}

for track in 1 2; do
  repo="safffrron/${ENROLLMENT}-Week01-Track${track}-20-Submission01"
  metadata="$(prepare_metadata "$SOURCE20" "$track" 20)"
  make_public_repo "$repo"
  upload_code "$repo" "$metadata"
  remove_generated_hub_files "$repo"
  if [[ "$MODE" == "full" ]]; then
    hf upload "$repo" "$B20_ART" r13_short_b_m3l4a8e8_body_token_zlib.ptz
    hf upload "$repo" "${B20_ART}.json" r13_short_b_m3l4a8e8_body_token_zlib.ptz.json
    hf upload "$repo" "${B20_ART}.keep_ids.json" r13_short_b_m3l4a8e8_body_token_zlib.ptz.keep_ids.json
  fi
done

for track in 1 2; do
  repo="safffrron/${ENROLLMENT}-Week01-Track${track}-40-Submission01"
  metadata="$(prepare_metadata "$SOURCE40" "$track" 40)"
  remote_artifact="week01_track${track}_40_block64.pt"
  make_public_repo "$repo"
  upload_code "$repo" "$metadata"
  remove_generated_hub_files "$repo"
  if [[ "$MODE" == "full" ]]; then
    hf upload "$repo" "$C40_ART" "$remote_artifact"
    hf upload "$repo" "${C40_ART}.json" "${remote_artifact}.json"
    hf upload "$repo" "$C40_REPORT" block_adaptive_report.json
  fi
done

if [[ "$MODE" == "full" ]]; then
  sha256sum "$B20_ART" "$C40_ART"
  echo "Uploaded four complete public Week-1 Hugging Face repositories from $PROJECT_ROOT."
else
  echo "Refreshed metadata in four public Week-1 Hugging Face repositories; artifacts were untouched."
fi
