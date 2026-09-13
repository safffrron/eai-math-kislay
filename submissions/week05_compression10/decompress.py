#!/usr/bin/env python3
"""Offline decompression entrypoint; model_name is informational only."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model_name', required=True)
    p.add_argument('--checkpoint_path', type=Path, required=True)
    p.add_argument('--output_path', type=Path, required=True)
    args = p.parse_args()
    from decompression.restore import reconstruct
    print(json.dumps(reconstruct(args.checkpoint_path, args.output_path), indent=2))


if __name__ == '__main__':
    main()
