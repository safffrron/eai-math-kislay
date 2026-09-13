#!/usr/bin/env python3
"""Compress a local Qwen3.5 base checkpoint with supplied calibration data."""
import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model_name', required=True, help='Informational name; never downloaded')
    p.add_argument('--checkpoint_path', type=Path, required=True, help='Local BF16 base HF directory')
    p.add_argument('--output_path', type=Path, required=True)
    p.add_argument('--calibration_dir', type=Path, default=Path(__file__).parent/'compression/calibration',
                   help='Local traces + frozen R38/R39 train/validation files; see README')
    p.add_argument('--work_dir', type=Path)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--prepared_source', action='store_true', help='Input is already the short2500 BF16 teacher; skip brevity SFT')
    p.add_argument('--pack_learned', type=Path, help='Explicit packaging-only mode: local learned R39 .pt; no training is claimed')
    args = p.parse_args()
    from compression.pipeline import run
    run(args)


if __name__ == '__main__':
    main()
