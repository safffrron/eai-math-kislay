#!/usr/bin/env python3
"""Search the project's durable experiment memory before designing a round.

The repository deliberately has several sources of truth because they answer
different questions:

* decision trees say whether a mechanism is open, adopted, built, or dead;
* records preserve exact evaluation configurations and scores;
* round archives/checkpoints preserve causal interpretation and reopen rules.

This command queries all of them at once. It is a design guard, not a semantic
oracle: a textual match means "read this evidence before claiming novelty."

    python scripts/experiment_lookup.py "structured pruning"
    python scripts/experiment_lookup.py "JSD" --status DEAD
    python scripts/experiment_lookup.py "m3l4a8e8" --kind record
    python scripts/experiment_lookup.py "student visited" --json
"""

from __future__ import annotations

import argparse
import json
import re
import runpy
from dataclasses import asdict, dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WORD_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class Entry:
    kind: str
    label: str
    status: str
    source: str
    detail: str
    corpus: str


def normalized(value: str) -> str:
    return " ".join(WORD_RE.findall(value.casefold()))


def compact(value: object, limit: int = 220) -> str:
    text = re.sub(r"\s+", " ", str(value)).strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def walk_tree(node: dict, source: str, lineage: tuple[str, ...] = ()) -> list[Entry]:
    label = str(node["label"])
    path = lineage + (label,)
    detail = str(node.get("note") or node.get("gate") or "")
    corpus = " ".join(path) + " " + detail + " " + str(node.get("gate", ""))
    rows = [
        Entry(
            kind="method",
            label=label,
            status=str(node["status"]),
            source=source,
            detail=compact(detail),
            corpus=normalized(corpus),
        )
    ]
    for child in node.get("children", []):
        rows.extend(walk_tree(child, source, path))
    return rows


def tree_entries() -> list[Entry]:
    standard = runpy.run_path(str(ROOT / "scripts/render_tree.py"))
    rows = walk_tree(standard["TREE"], "scripts/render_tree.py")
    rows.extend(walk_tree(standard["SHARED"], "scripts/render_tree.py"))
    for bucket, tree in standard["BUCKET_TREES"].items():
        rows.extend(walk_tree(tree, f"scripts/render_tree.py#bucket-{bucket}"))

    cross_domain = runpy.run_path(str(ROOT / "scripts/render_out_of_box.py"))
    for field in cross_domain["FIELDS"]:
        rows.extend(
            walk_tree(
                field["root"],
                f"scripts/render_out_of_box.py#{normalized(field['name']).replace(' ', '-')}",
            )
        )
    return rows


def record_entries() -> list[Entry]:
    rows = []
    for path in sorted((ROOT / "experiments/records").glob("*.json")):
        payload = json.loads(path.read_text())
        label = str(payload.get("checkpoint", path.stem))
        metrics = {
            key: payload[key]
            for key in ("accuracy", "parse_rate", "truncation_rate", "size_gb", "run_name")
            if key in payload
        }
        rows.append(
            Entry(
                kind="record",
                label=label,
                status="EVALUATED",
                source=str(path.relative_to(ROOT)),
                detail=compact(json.dumps(metrics, sort_keys=True)),
                corpus=normalized(label + " " + path.stem + " " + json.dumps(payload)),
            )
        )
    return rows


def document_entries() -> list[Entry]:
    rows = []
    paths = sorted((ROOT / "experiments/rounds").glob("*/ROUND.md"))
    paths += sorted((ROOT / "experiments/rounds").glob("*/archived-summary.json"))
    # Reviewed imports must not collide with a server collector's runtime file.
    paths += sorted((ROOT / "experiments/rounds").glob("*/reviewed-evidence.json"))
    paths += sorted((ROOT / "experiments/rounds").glob("*/reviewed-metrics.json"))
    paths += sorted((ROOT / "docs/checkpoints").glob("CHECKPOINT-*.md"))
    # Detailed reviews and archived decisions contain information absent from
    # ROUND.md/collector JSON. Keep them searchable after navigation cleanup.
    for pattern in ("*/ANALYSIS.md", "*/FAILURE-REVIEW.md", "*/QUESTION-AUDIT.md"):
        paths += sorted((ROOT / "experiments/rounds").glob(pattern))
    for area in ("planning", "history", "research"):
        paths += sorted((ROOT / "docs" / area).glob("*.md"))
    paths.append(ROOT / "docs/HANDOFF.md")
    for path in paths:
        text = path.read_text(errors="replace")
        if path.suffix == ".json":
            payload = json.loads(text)
            label = path.parent.name
            status = str(payload.get("status", "ARCHIVED")).upper()
            detail = compact(payload.get("decision", payload.get("design", "archived evidence")))
            kind = "archive"
        else:
            first = next((line.lstrip("# ") for line in text.splitlines() if line.startswith("#")), path.stem)
            label = first
            status_match = re.search(r"(?im)^status:\s*\*\*([^*]+)", text)
            status = compact(status_match.group(1), 80) if status_match else "DOCUMENTED"
            if path.parent == ROOT / "docs/history":
                status = "HISTORICAL"
            detail = compact(" ".join(text.splitlines()[1:8]))
            kind = ("round" if path.name == "ROUND.md" else
                    "checkpoint" if path.name.startswith("CHECKPOINT-") else "document")
        rows.append(
            Entry(
                kind=kind,
                label=label,
                status=status,
                source=str(path.relative_to(ROOT)),
                detail=detail,
                corpus=normalized(label + " " + text),
            )
        )
    return rows


def build_entries() -> list[Entry]:
    return tree_entries() + record_entries() + document_entries()


def search_entries(
    entries: list[Entry], query: str, *, kind: str = "", status: str = ""
) -> list[Entry]:
    terms = normalized(query).split()
    wanted_kind = kind.casefold()
    wanted_status = status.casefold()
    matches = [
        row
        for row in entries
        if (not wanted_kind or row.kind.casefold() == wanted_kind)
        and (not wanted_status or row.status.casefold() == wanted_status)
        and all(term in row.corpus for term in terms)
    ]
    query_norm = normalized(query)
    return sorted(
        matches,
        key=lambda row: (
            row.status == "HISTORICAL",
            normalized(row.label) != query_norm,
            not normalized(row.label).startswith(query_norm),
            {"method": 0, "record": 1, "archive": 2, "round": 3, "checkpoint": 4}.get(row.kind, 9),
            row.label,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="Words that must all occur in an entry")
    parser.add_argument("--kind", choices=("method", "record", "archive", "round", "checkpoint", "document"), default="")
    parser.add_argument("--status", default="", help="Exact status filter, for example DEAD or OPEN")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    matches = search_entries(build_entries(), args.query, kind=args.kind, status=args.status)
    visible = matches[: args.limit]
    if args.json:
        print(json.dumps({"query": args.query, "matches": [asdict(row) | {"corpus": None} for row in visible], "total": len(matches)}, indent=2))
        return

    print(f"EXPERIMENT LOOKUP: {args.query!r} — {len(matches)} match(es)")
    if not matches:
        print("No textual match. This does not prove novelty; inspect both maintained trees before adding a new family.")
        return
    for row in visible:
        print(f"\n[{row.kind.upper():10}] {row.status:<18} {row.label}")
        print(f"  source: {row.source}")
        if row.detail:
            print(f"  {row.detail}")
    if len(matches) > len(visible):
        print(f"\n… {len(matches) - len(visible)} more; increase --limit or narrow the query")
    print("\nDesign rule: DEAD/closed evidence needs a changed premise and explicit reopen condition; an exact config must never be rerun accidentally.")


if __name__ == "__main__":
    main()
