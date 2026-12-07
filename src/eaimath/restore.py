"""Restore an exact finalist to a new local BF16 checkpoint, offline."""
import argparse
import json
import os
from pathlib import Path

from .finalists import FINALISTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', type=int, required=True, choices=sorted(FINALISTS))
    parser.add_argument('--checkpoint_path', type=Path, required=True)
    parser.add_argument('--output_path', type=Path, required=True)
    args = parser.parse_args()
    os.environ['HF_HUB_OFFLINE'] = os.environ['TRANSFORMERS_OFFLINE'] = '1'
    from .week5_container import file_sha
    from .week5_restore import reconstruct
    if file_sha(args.checkpoint_path/'model.safetensors') != FINALISTS[args.target][1]:
        parser.error('Weight SHA-256 does not match the selected target; no output written')
    receipt = reconstruct(args.checkpoint_path, args.output_path, decode_workers=4,
                          expected_target=args.target)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
