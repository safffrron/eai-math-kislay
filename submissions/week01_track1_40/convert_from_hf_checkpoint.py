#!/usr/bin/env python3
"""CLI wrapper for the required Hugging Face compression conversion."""

from __future__ import annotations

import argparse

from code import convert_from_hf_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("output")
    args = parser.parse_args()
    convert_from_hf_checkpoint(args.model, args.output)


if __name__ == "__main__":
    main()

