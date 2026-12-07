"""Recover only the historic A vocabulary seed, not model weights or evaluation data."""
import json
from pathlib import Path
import sys
import torch

kit=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(kit/"src"))
from eaimath.week5_container import file_sha, read_container

if __name__=="__main__":
    parent,out=map(Path,sys.argv[1:])
    expected="53291b40e522f6d4b4dd8f646a310049939cdb30c8ff0025712215c6dcba9105"
    if file_sha(parent/"model.safetensors")!=expected:raise ValueError("Wrong midterm A parent")
    data,_,_=read_container(parent,workers=4)
    seed=dict(keep_ids=data["keep_ids"].int(),embedding_predictor=data["embedding_predictor"])
    if seed["keep_ids"].numel()!=30000 or not seed["embedding_predictor"]:raise ValueError("Invalid frozen seed")
    with out.open("xb") as f:torch.save(seed,f)
    print(json.dumps(dict(source_sha256=expected,rows=seed["keep_ids"].numel(),bytes=out.stat().st_size,
        scope="Recovered the two tensor fields read by R38 configure_embeddings; not original file serialization")))
