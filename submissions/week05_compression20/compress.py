#!/usr/bin/env python3
"""Budgeted mixed-bit quantization from local inputs; no downloads."""
import argparse
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model_name',required=True,help='Informational only')
    p.add_argument('--checkpoint_path',type=Path,required=True,help='Local original BF16 HF directory')
    p.add_argument('--output_path',type=Path,required=True)
    p.add_argument('--calibration_dir',type=Path,default=Path(__file__).parent/'compression/calibration')
    p.add_argument('--work_dir',type=Path)
    p.add_argument('--prepared_source',action='store_true',help='Input is already the short2500 teacher')
    p.add_argument('--autoround_artifact',type=Path,help='Packaging-only: local fitted AutoRound200 .ptz')
    p.add_argument('--gptq_artifact',type=Path,help='Packaging-only: matching local calibrated MLP3 .ptz')
    args=p.parse_args()
    if bool(args.autoround_artifact)!=bool(args.gptq_artifact):
        p.error('Packaging-only mode needs both fitted artifacts')
    from compression.pipeline import run
    run(args)


if __name__=='__main__':main()
