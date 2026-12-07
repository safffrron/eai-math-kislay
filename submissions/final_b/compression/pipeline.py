"""Run the selected research path; no dependency on a precompressed model."""
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent

def compress(base,out):
    if not (base/"config.json").is_file() or not any(base.glob("*.safetensors")):
        raise ValueError("checkpoint_path must be a local Qwen3.5-4B BF16 checkpoint")
    if out==base or base in out.parents or out in base.parents:
        raise ValueError("Keep the output separate from the original checkpoint")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError("output_path must be absent or empty")
    out.parent.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ, PYTHONPATH=str(HERE/"src"), HF_HUB_OFFLINE="1",
             TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", PYTHONNOUSERSITE="1")
    with tempfile.TemporaryDirectory(prefix=".encoder-",dir=out.parent) as scratch:
        work=Path(scratch)
        (work/"scripts").symlink_to(HERE/"scripts",target_is_directory=True)
        for where in ("r48","r52"):
            p=work/".work"/where/"vendor";p.parent.mkdir(parents=True,exist_ok=True)
            p.symlink_to(HERE/"upstream"/where,target_is_directory=True)
        for p in (HERE/"calibration").rglob("*.gz"):
            dest=work/"data"/p.relative_to(HERE/"calibration").with_suffix("")
            dest.parent.mkdir(parents=True,exist_ok=True)
            with gzip.open(p,"rb") as src, dest.open("wb") as dst:shutil.copyfileobj(src,dst)
        src="checkpoints/r14_qwen3.5_short2500"
        def call(*args):
            subprocess.run([sys.executable,*map(str,args)],cwd=work,env=env,check=True)
        call("scripts/09_brevity_sft.py","--model",base,"--traces","data/traces.jsonl","--out",src,
             "--epochs",1,"--batch-size",1,"--grad-accum",16,"--lr",5e-5,"--lora-rank",16,
             "--lora-alpha",32,"--max-length",4096,"--max-trace-tokens",2500,"--seed",6013,"--device","cuda:0")
        call("-c","import json; from eaimath import frontier48 as f; f.atomic_json(f.DATA/'manifest.json', "
             "{'source_sha256':{str(p):f.sha(p) for p in f.resolve_safetensor_files(f.SOURCE)}})")
        call("scripts/256_capture_round48_hessians.py",src,"short2500")
        for band in ("b","c"):call("scripts/250_build_round48.py","qtip_"+band)
        call("scripts/258_build_round49.py","b_qtip_out4")
        (work/"data/r52/parents.json").write_text(json.dumps(
            {"b_parent":{"path":"checkpoints/r49/packages/b_qtip_out4"}}))
        call("scripts/284_train_round52.py","b_delete_anchor","--until-step",128,"--device","cuda:0")
        pkg=work/"checkpoints/r52/packages/b_delete_anchor_s128"
        if json.loads((pkg/"r52-build.json").read_text())["status"]!="SIZE_PASS":
            raise ValueError("Rebuilt model does not fit; no output copied")
        out.mkdir(exist_ok=True)
        (pkg/"model.safetensors").replace(out/"model.safetensors")
