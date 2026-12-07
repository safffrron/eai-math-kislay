"""Assemble a portable B encoder in private staging from retained training inputs.

No credentials, network calls, checkpoint weights, or evaluation data are copied.
"""
import ast
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from stage_final_sources import ARCHIVE, SCRIPTS

QTIP=("qtip","e90c6688c8dfae326a3a81b5eb032db7c6680ec0","r48",
      ["lib/utils/matmul_had.py","lib/utils/math_utils.py","lib/codebook/bitshift.py","lib/algo/ldlq.py"])
DELETE=("deletion","94f0340ebb574f95bb41d844165253a6785e215e","r52",
        ["src/learnable_sparsity/differentiable_mask.py"])
SOURCES=("traces.jsonl","r48/calibration.jsonl","r52/train.jsonl","r52/validation.jsonl")

def build(repo,decoder,entry):
    repo,decoder,entry=map(lambda x:Path(x).resolve(),(repo,decoder,entry))
    here=Path(__file__).resolve().parents[1]/"submissions/final_b"
    shutil.copytree(here,entry,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    shutil.copyfile(decoder/"decompress.py",entry/"decompress.py")
    shutil.copytree(decoder/"decompression",entry/"decompression",ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    dst=entry/"compression"
    def git(path,*args):return subprocess.check_output(["git","-C",str(path),*args])
    paths=git(repo,"ls-tree","-r","--name-only",ARCHIVE,"src/eaimath").decode().splitlines()
    packages={Path(p).stem:p for p in paths if p.endswith(".py") and len(Path(p).parts)==3}
    queue=["scripts/"+n+".py" for n in SCRIPTS[20]]+[packages["__init__"]]
    copied=set()
    while queue:
        p=queue.pop()
        if p in copied:continue
        copied.add(p)
        body=git(repo,"show",ARCHIVE+":"+p)
        out=dst/p;out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes(body)
        for node in ast.walk(ast.parse(body)):
            names=[]
            if isinstance(node,ast.Import):
                names=[a.name.split(".")[1] for a in node.names if a.name.startswith("eaimath.")]
            if isinstance(node,ast.ImportFrom):
                mod=node.module or ""
                if mod=="eaimath" or node.level and not mod:names=[a.name for a in node.names]
                elif mod.startswith("eaimath."):names=[mod.split(".")[1]]
                elif node.level:names=[mod.split(".")[0]]
            queue.extend(packages[n] for n in names if n in packages)
    for n,pin,slot,items in (QTIP,DELETE):
        checkout=repo/".work"/slot/"vendor"/n
        if git(checkout,"rev-parse","HEAD").decode().strip()!=pin:raise ValueError(f"Unexpected {n} revision")
        for rel in ["LICENSE",*items]:
            out=dst/"upstream"/slot/n/rel;out.parent.mkdir(parents=True,exist_ok=True)
            out.write_bytes(git(checkout,"show",pin+":"+rel))
    # Only replace the checkout verifier with an equivalent pinned-file verifier:
    # a sparse final submission cannot contain a nested external .git directory.
    rel=DELETE[-1][0]
    digest=hashlib.sha256((dst/"upstream/r52/deletion"/rel).read_bytes()).hexdigest()
    (dst/"src/eaimath/vendor52.py").write_text(
        "from functools import cache\nfrom pathlib import Path\nimport hashlib,importlib.util\n"
        "@cache\ndef numerical(name):\n"
        "    if name!='deletion':raise ValueError(name)\n"
        f"    p=Path('.work/r52/vendor/deletion')/{rel!r}\n"
        f"    if hashlib.sha256(p.read_bytes()).hexdigest()!={digest!r}:raise ValueError('Pinned deletion source changed')\n"
        "    spec=importlib.util.spec_from_file_location('final_deletion',p)\n"
        "    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod\n")
    for n in SOURCES:
        p=dst/"calibration"/(n+".gz");p.parent.mkdir(parents=True,exist_ok=True)
        with (repo/"data"/n).open("rb") as src, p.open("wb") as raw:
            with gzip.GzipFile(fileobj=raw,mode="wb",mtime=0) as z:shutil.copyfileobj(src,z)
    print(json.dumps({"path":str(entry),"source_files":len(copied),"corpora":SOURCES,
                      "publication":"private draft; full base-to-weight replay not executed"}))

if __name__=="__main__":build(*sys.argv[1:])
