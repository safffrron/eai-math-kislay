#!/usr/bin/env python3
"""Assert complete coverage and freeze all remaining-tree premise reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from importlib.util import module_from_spec, spec_from_file_location


def families() -> tuple[str, ...]:
    path = Path(__file__).with_name("84_probe_tree_family.py")
    spec = spec_from_file_location("round25_tree_probe", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import tree family roster")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.FAMILIES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = {}
    for family in families():
        path = args.reports / f"{family}.json"
        if not path.is_file():
            raise SystemExit(f"missing remaining-tree report: {path}")
        row = json.loads(path.read_text())
        if row.get("format") != "eaimath-tree-exhaustion-screen-v1" or row.get("family") != family:
            raise SystemExit(f"invalid remaining-tree report: {path}")
        rows[family] = row
    passed = [name for name, row in rows.items() if row["passed_frozen_gate"]]
    payload = {
        "format": "eaimath-tree-exhaustion-freeze-v1",
        "families": list(rows),
        "passed_frozen_gate": passed,
        "failed_frozen_gate": [name for name in rows if name not in passed],
        "reports": rows,
        "interpretation": (
            "All previously open bounded premise tests are represented. Supporting codecs "
            "may pass without becoming accuracy candidates; any representation pass must be "
            "resolved inside Round 25 before declaring the next round new territory."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({key: payload[key] for key in (
        "families", "passed_frozen_gate", "failed_frozen_gate", "interpretation"
    )}, indent=2))


if __name__ == "__main__":
    main()
