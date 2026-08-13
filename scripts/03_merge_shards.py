#!/usr/bin/env python3
"""Merge shard results from a data-parallel eval run into one summary.

    python scripts/03_merge_shards.py --prefix baseline_bf16_aime25_n30_t32768
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from eaimath.evaluate import MathPrediction, format_summary, summarize, summarize_by_source


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", required=True, help="Run name without the _shardNofM suffix")
    parser.add_argument("--experiments-dir", type=Path, default=Path("experiments"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    shard_dirs = sorted(args.experiments_dir.glob(f"{args.prefix}_shard*of*"))
    if not shard_dirs:
        # run_sharded.sh deliberately supports a single physical GPU. In that
        # case 02_baseline_eval does not add a redundant `_shard0of1` suffix and
        # has already written the final directory. Treat that successful output
        # as merged instead of reporting a false failure after generation ends.
        final_summary = args.experiments_dir / args.prefix / "summary.json"
        if final_summary.is_file():
            print(f"single-GPU run already wrote {final_summary}; no merge needed")
            return
        raise SystemExit(f"No shard directories matching {args.prefix}_shard*of* found")

    predictions: list[MathPrediction] = []
    configs: list[dict] = []
    for shard_dir in shard_dirs:
        generations = shard_dir / "generations.jsonl"
        if not generations.exists():
            print(f"  skipping {shard_dir.name}: no generations.jsonl")
            continue
        with generations.open() as fh:
            for line in fh:
                predictions.append(MathPrediction(**json.loads(line)))
        configs.append(json.loads((shard_dir / "summary.json").read_text())["config"])
        print(f"  merged {shard_dir.name}")

    if not predictions:
        raise SystemExit("No predictions found in any shard")

    # Guard against merging shards that were not run with the same settings.
    varying = {k for c in configs for k in c if len({json.dumps(c.get(k)) for c in configs}) > 1}
    varying -= {"shard_index", "elapsed_seconds", "device"}
    if varying:
        print(f"  WARNING: shards disagree on config keys: {sorted(varying)}")

    merged_config = {**configs[0], "shard_index": "merged"}
    summary = {
        "run_name": args.prefix,
        "config": merged_config,
        "num_shards_merged": len(configs),
        "overall": summarize(predictions),
        "by_source": summarize_by_source(predictions),
    }

    out = args.experiments_dir / args.prefix
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    # Preserve the merged raw evidence as well as its aggregates. Weekly
    # manifests and paired comparisons cannot be reconstructed from summary
    # percentages alone. Sorting makes the file deterministic across GPU count.
    with (out / "generations.jsonl").open("w") as handle:
        for prediction in sorted(predictions, key=lambda row: row.example_id):
            handle.write(json.dumps(asdict(prediction)) + "\n")

    print(f"\n=== {args.prefix} (merged from {len(configs)} shards) ===")
    print(format_summary(summary))
    print(f"\nwrote {out}/summary.json and generations.jsonl")


if __name__ == "__main__":
    main()
