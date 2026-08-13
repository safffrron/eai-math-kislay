#!/usr/bin/env python3
"""CLI wrapper for the required compressed-checkpoint to BF16 conversion."""

from __future__ import annotations

import argparse

from code import convert_to_hf_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_model")
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    args = parser.parse_args()
    convert_to_hf_checkpoint(args.base_model, args.checkpoint, args.output)


if __name__ == "__main__":
    main()

