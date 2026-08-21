#!/usr/bin/env bash
# Create and upload all four public Week-2 Hugging Face submissions from Pandu.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${1:-$(cd "$SCRIPT_DIR/.." && pwd)}"
ENROLLMENT="25M2111"
B_BASE="$PROJECT_ROOT/checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz"
B_KEEP="${B_BASE}.keep_ids.json"
B_ADAPTER="$PROJECT_ROOT/checkpoints/r18/adapters/b_postq_jsd_r8"
C_ART="$PROJECT_ROOT/checkpoints/r18/artifacts/c_nested_tail.pt"
C_REPORT="$PROJECT_ROOT/checkpoints/r18/allocations/c_nested_tail/block_adaptive_report.json"
STAGE_ROOT="$(mktemp -d)"

cleanup() {
  if [[ -d "$STAGE_ROOT" ]]; then rm -rf "$STAGE_ROOT"; fi
}
trap cleanup EXIT

required=(
  "$B_BASE" "${B_BASE}.json" "$B_KEEP"
  "$B_ADAPTER/adapter_config.json" "$B_ADAPTER/adapter_model.safetensors"
  "$B_ADAPTER/training_report.json" "$C_ART" "${C_ART}.json" "$C_REPORT"
)
for path in "${required[@]}"; do
  [[ -f "$path" ]] || { echo "missing required input: $path" >&2; exit 1; }
done

cd "$PROJECT_ROOT"
python scripts/69_prepare_week2_submissions.py --github-root "$STAGE_ROOT/github"

make_public_repo() {
  local repo="$1"
  if hf repos --help >/dev/null 2>&1; then
    hf repos create "$repo" --exist-ok
  else
    hf repo create "$repo" --exist-ok
  fi
  python -c 'import sys; from huggingface_hub import HfApi; HfApi().update_repo_settings(sys.argv[1], private=False)' "$repo"
}

upload_metadata() {
  local repo="$1" source="$2"
  local card="$STAGE_ROOT/$(echo "$repo" | tr '/' '_')-README.md"
  python -c '
import pathlib, sys
source, target = map(pathlib.Path, sys.argv[1:])
frontmatter = """---
library_name: transformers
pipeline_tag: text-generation
base_model: Qwen/Qwen3.5-4B
tags:
- qwen3.5
- quantization
- cs6013
---

"""
text = source.read_text()
target.write_text(text if text.startswith("---\n") else frontmatter + text)
' "$source/README.md" "$card"
  hf upload "$repo" "$card" README.md
  hf upload "$repo" "$source/code.py" code.py
  hf upload "$repo" "$source/pyproject.toml" pyproject.toml
  hf upload "$repo" "$source/src" src
  hf upload "$repo" "$source/configs" configs
  hf upload "$repo" "$source/results" results
  if [[ -f "$source/CUDA_ACCELERATION.md" ]]; then
    hf upload "$repo" "$source/CUDA_ACCELERATION.md" CUDA_ACCELERATION.md
  fi
}

write_hub_manifest() {
  local track="$1" target="$2" output="$3"
  python -c '
import hashlib, json, pathlib, sys
track, target, output, base, keep, adapter, c_art, c_report = sys.argv[1:]
def digest(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b""): h.update(chunk)
    return h.hexdigest()
if target == "20":
    root=pathlib.Path(adapter)
    files={}
    for p in sorted(root.rglob("*")):
        if not p.is_file(): continue
        name=str(p.relative_to(root))
        if name == "README.md": name = "ADAPTER_NOTES.md"
        files[name]={"bytes":p.stat().st_size,"sha256":digest(p)}
    data={"track":int(track),"target":20,"charged_bytes":pathlib.Path(base).stat().st_size+pathlib.Path(keep).stat().st_size+sum(v["bytes"] for v in files.values()),"base":{"bytes":pathlib.Path(base).stat().st_size,"sha256":digest(base)},"keep_ids":{"bytes":pathlib.Path(keep).stat().st_size,"sha256":digest(keep)},"adapter_files":files}
else:
    data={"track":int(track),"target":40,"charged_bytes":pathlib.Path(c_art).stat().st_size,"artifact":{"bytes":pathlib.Path(c_art).stat().st_size,"sha256":digest(c_art)},"allocation_report":{"bytes":pathlib.Path(c_report).stat().st_size,"sha256":digest(c_report)}}
pathlib.Path(output).write_text(json.dumps(data,indent=2)+"\n")
' "$track" "$target" "$output" "$B_BASE" "$B_KEEP" "$B_ADAPTER" "$C_ART" "$C_REPORT"
}

for track in 1 2; do
  for target in 20 40; do
    repo="safffrron/${ENROLLMENT}-Week02-Track${track}-${target}-Submission01"
    source="$STAGE_ROOT/github/$ENROLLMENT/Week02/Track${track}_${target}/Submission01"
    make_public_repo "$repo"
    upload_metadata "$repo" "$source"
    manifest="$STAGE_ROOT/hf-manifest-track${track}-${target}.json"
    write_hub_manifest "$track" "$target" "$manifest"
    hf upload "$repo" "$manifest" artifact-manifest.json
    if [[ "$target" == "20" ]]; then
      hf upload "$repo" "$B_BASE" week02_20_base.ptz
      hf upload "$repo" "${B_BASE}.json" week02_20_base.ptz.json
      hf upload "$repo" "$B_KEEP" week02_20_keep_ids.json
      hf upload "$repo" "$B_ADAPTER/adapter_config.json" adapter/adapter_config.json
      hf upload "$repo" "$B_ADAPTER/adapter_model.safetensors" adapter/adapter_model.safetensors
      hf upload "$repo" "$B_ADAPTER/training_report.json" adapter/training_report.json
      # PEFT generated README metadata names a local training path as its base
      # model. Hugging Face correctly rejects that value as a model ID. Keep
      # the byte-identical provenance text under a non-card filename instead.
      if [[ -f "$B_ADAPTER/README.md" ]]; then
        hf upload "$repo" "$B_ADAPTER/README.md" adapter/ADAPTER_NOTES.md
      fi
    else
      hf upload "$repo" "$C_ART" week02_40_tail_fisher_block64.pt
      hf upload "$repo" "${C_ART}.json" week02_40_tail_fisher_block64.pt.json
      hf upload "$repo" "$C_REPORT" block_adaptive_report.json
    fi
    python -c '
import sys
from huggingface_hub import HfApi
repo, target = sys.argv[1:]
files = HfApi().list_repo_files(repo)
required = {"code.py", "README.md", "artifact-manifest.json"}
if target == "20":
    required |= {"week02_20_base.ptz", "week02_20_base.ptz.json", "week02_20_keep_ids.json", "adapter/adapter_config.json", "adapter/adapter_model.safetensors", "adapter/training_report.json", "adapter/ADAPTER_NOTES.md"}
else:
    required |= {"week02_40_tail_fisher_block64.pt", "week02_40_tail_fisher_block64.pt.json", "block_adaptive_report.json"}
missing = sorted(required - set(files))
assert not missing, f"{repo} is missing uploaded files: {missing}"
print(repo, len(files), "files; required payload: PASS")
' "$repo" "$target"
  done
done

sha256sum "$B_BASE" "$B_KEEP" "$C_ART"
echo "All four public Week-2 Hugging Face repositories are uploaded and indexed."
