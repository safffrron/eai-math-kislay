#!/usr/bin/env python3
"""Migrate the pre-exhaustion Round-25 progress state without losing work."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    if not args.state.is_file():
        return
    state = json.loads(args.state.read_text())
    manifest = json.loads(args.manifest.read_text())
    if state.get("version") == manifest.get("version"):
        return
    if state.get("version") != "r25-v1" or manifest.get("version") != "r25-v2":
        raise SystemExit(
            f"unsupported Round-25 progress migration: "
            f"{state.get('version')} -> {manifest.get('version')}"
        )
    previous = {task["key"]: task for task in state.get("tasks", [])}
    tasks = []
    for definition in manifest["tasks"]:
        if definition["key"] in previous:
            row = dict(previous[definition["key"]])
            row["label"] = definition["label"]
            row["expected_minutes"] = float(definition.get("expected_minutes", 1))
        else:
            row = {
                "key": definition["key"],
                "label": definition["label"],
                "expected_minutes": float(definition.get("expected_minutes", 1)),
                "status": "pending",
            }
        tasks.append(row)
    state["version"] = manifest["version"]
    state["tasks"] = tasks
    temporary = args.state.with_suffix(args.state.suffix + ".tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    temporary.replace(args.state)
    print("migrated Round-25 progress r25-v1 -> r25-v2; completed work preserved")


if __name__ == "__main__":
    main()
