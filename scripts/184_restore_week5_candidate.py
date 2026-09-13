#!/usr/bin/env python3
"""Offline local validation restore, without touching the running research env."""
import argparse
import json
import os
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'


def main():
    import torch
    from eaimath.week5_restore import reconstruct
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model_name', default='Qwen/Qwen3.5-4B', help='Reference only; never used for downloads')
    p.add_argument('--checkpoint_path', required=True)
    p.add_argument('--output_path', required=True)
    p.add_argument('--report', type=Path, help='Optional research evidence outside the checkpoint')
    args = p.parse_args()
    torch.set_num_threads(8)
    result = reconstruct(args.checkpoint_path, args.output_path)
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
