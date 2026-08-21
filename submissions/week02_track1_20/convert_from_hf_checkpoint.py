#!/usr/bin/env python3
"""CLI for the required Hugging Face-to-compressed conversion."""

import argparse

from code import convert_from_hf_checkpoint


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("output")
    args = parser.parse_args()
    convert_from_hf_checkpoint(args.model, args.output)
