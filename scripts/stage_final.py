"""Private, label-independent decoder/checkpoint staging. Does not publish anything."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from eaimath.finalists import FINALISTS

DECODER = '''"""Course entry point. The checkpoint is self-contained; model_name is informational."""
import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model_name", default="Qwen-3.5-4B")
    p.add_argument("--checkpoint_path", required=True, type=Path)
    p.add_argument("--output_path", required=True, type=Path)
    a = p.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1")
    from decompression.week5_restore import reconstruct
    print(json.dumps(reconstruct(a.checkpoint_path, a.output_path, decode_workers=4,
                                 expected_target=TARGET), indent=2))
'''

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def stage(root, models):
    root.mkdir(parents=True, exist_ok=True)
    for target, (rel, expected) in FINALISTS.items():
        item = root / f"Compression_{target}"
        src = models / rel / "model.safetensors"
        # A fresh staging directory prevents mixing earlier trial results or code.
        if item.exists():
            raise FileExistsError(f"Choose a fresh staging directory: {item}")
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            draft = Path(tmp) / "entry"
            entry = draft / "Submission01"
            dec = entry / "decompression"
            weights = draft / "hf"
            dec.mkdir(parents=True); weights.mkdir()
            for module in ("week5_restore", "week5_container", "embedding_predictor", "pack", "qtip_decode"):
                shutil.copyfile(REPO / "src" / "eaimath" / (module+".py"), dec / (module+".py"))
            (dec/"__init__.py").touch()
            (entry/"decompress.py").write_text(DECODER.replace("expected_target=TARGET", f"expected_target={target}"))
            shutil.copyfile(src, weights/"model.safetensors")
            sha = digest(weights/"model.safetensors")
            if sha != expected:
                raise ValueError(f"{target}%: selected checkpoint SHA mismatch")
            (draft/"stage.json").write_text(json.dumps(dict(target=target, sha256=sha,
                weight_bytes=src.stat().st_size, publication="NOT PUBLISHED",
                scope="private decoder and exact HF payload only; not a complete submission"), indent=2))
            os.rename(draft, item)
        print(f"{target}% staged privately: {sha}", flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    p.add_argument("--models", type=Path, default=REPO)
    args = p.parse_args()
    stage(args.stage.resolve(), args.models.resolve())
