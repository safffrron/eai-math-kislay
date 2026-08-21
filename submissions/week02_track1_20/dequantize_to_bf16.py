#!/usr/bin/env python3
"""CLI for the required compressed-to-BF16 conversion."""

import argparse

from code import convert_to_hf_checkpoint


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_model")
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    args = parser.parse_args()
    convert_to_hf_checkpoint(args.base_model, args.checkpoint, args.output)
