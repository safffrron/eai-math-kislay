"""Keep the original compression code and a private inventory beside the drafts.

This provenance kit is not a public submission folder and contains no model
weights. Never mark a freezer inventory as a successful compressor replay.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ARCHIVE="298a9c5455571aba7882b95fdfc51e1457af2a1f"
SCRIPTS={
    10:["09_brevity_sft","161_prepare_round38","162_learn_round38_a","170_train_round39_a",
        "178_train_round40_a","195_train_round41","225_train_round44"],
    20:["09_brevity_sft","250_build_round48","251_eval_round48","256_capture_round48_hessians",
        "258_build_round49","284_train_round52"],
}
INPUTS={
    10:["data/traces.jsonl","data/r44/offline.jsonl","data/r44/validation.jsonl",
        "data/r44/manifest.json","checkpoints/r43/packages/a_hidden/model.safetensors",
        "checkpoints/r38/shared.pt","data/r38/a_train512.jsonl","data/r38/a_val64.jsonl",
        *[f"data/r{r}/{n}.jsonl" for r in (39,40,41) for n in ("a_train","a_val")]],
    20:["data/traces.jsonl","data/r48/calibration.jsonl","data/r52/train.jsonl",
        "data/r52/validation.jsonl","checkpoints/r49/packages/b_qtip_out4/model.safetensors",
        ".work/r48/vendor/qtip/LICENSE",".work/r52/vendor/deletion/LICENSE",
        ".work/r52/vendor/deletion/src/learnable_sparsity/differentiable_mask.py",
        *[".work/r48/vendor/qtip/"+n for n in ("lib/utils/matmul_had.py","lib/utils/math_utils.py",
                                               "lib/codebook/bitshift.py","lib/algo/ldlq.py")]],
}
def main(repo,dst):
    repo,dst=Path(repo).resolve(),Path(dst).resolve()
    dst.mkdir(exist_ok=False,parents=True)
    index={}
    for t, items in SCRIPTS.items():
        paths=[f"scripts/{s}.py" for s in items]
        for p in paths:
            body=subprocess.check_output(["git","show",f"{ARCHIVE}:{p}"],cwd=repo)
            out=dst/str(t)/p; out.parent.mkdir(parents=True,exist_ok=True); out.write_bytes(body)
        entries={}
        for n in INPUTS[t]:
            f=repo/n
            if not f.is_file(): entries[n]=None; continue
            h=hashlib.sha256()
            with f.open("rb") as stream:
                for chunk in iter(lambda: stream.read(4<<20),b""):h.update(chunk)
            entries[n]={"bytes":f.stat().st_size,"sha256":h.hexdigest()}
        index[t]={"archived_scripts":paths,"historical_input_inventory":entries,
                  "missing_listed_paths":[k for k,v in entries.items() if v is None]}
    (dst/"index.json").write_text(json.dumps({"archive":ARCHIVE,"targets":index,
        "status":"private provenance only; not a standalone compressor replay"},indent=2)+"\n")
    for t,d in index.items():print(t,"missing listed paths:",d["missing_listed_paths"])

if __name__=="__main__":main(*sys.argv[1:])
