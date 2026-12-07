"""Compress the supplied local BF16 checkpoint. model_name is informational."""
import argparse
from pathlib import Path

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model_name",default="Qwen-3.5-4B")
    p.add_argument("--checkpoint_path",required=True,type=Path)
    p.add_argument("--output_path",required=True,type=Path)
    a=p.parse_args()
    from compression.pipeline import compress
    compress(a.checkpoint_path.resolve(),a.output_path.resolve())
