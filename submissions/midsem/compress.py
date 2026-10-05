#!/usr/bin/env python3
"""Compress a local Qwen3.5 checkpoint; model_name is informational."""
import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model_name', required=True)
    p.add_argument('--checkpoint_path', type=Path, required=True)
    p.add_argument('--output_path', type=Path, required=True)
    p.add_argument('--calibration_dir', type=Path, help='Local training corpora, as listed in README')
    p.add_argument('--work_dir', type=Path)
    p.add_argument('--prepared_source', action='store_true', help='Input already has short2500 SFT; skip only that stage')
    p.add_argument('--learned_artifact', type=Path, help='Explicit packaging-only mode; does not claim training reproduction')
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    if not args.learned_artifact and args.calibration_dir is None:
        p.error('Full reproduction requires --calibration_dir (see README)')
    from compression.pipeline import run
    run(args)


if __name__ == '__main__':
    main()
