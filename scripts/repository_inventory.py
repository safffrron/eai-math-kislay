#!/usr/bin/env python3
"""Read every tracked file; report syntax, ownership and exact duplicates.

No imports of experiment code, execution of runners, downloads or deletion.
Optional JSON output is machine-local (use .work/repository-inventory.json).
The inventory is mechanical coverage, not a claim of GPU/runtime correctness.
"""

import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import tomllib


ROOT = Path(__file__).resolve().parents[1]


def category(path):
    top = Path(path).parts[0]
    return {
        "src": "library", "scripts": "entrypoint", "tests": "test",
        "experiments": "evidence", "docs": "documentation",
        "submissions": "release-template", "reference": "starter-reference",
    }.get(top, "configuration")


def inspect_file(root, relative):
    path = root / relative
    row = dict(path=relative, category=category(relative), checks=[], errors=[])
    if path.is_symlink():
        row["errors"].append("symlink: inspect manually, not followed")
        return row
    if not path.is_file():
        row["errors"].append("missing tracked file")
        return row
    data = path.read_bytes()
    row.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        row["checks"].append("binary fingerprint only")
        return row
    row["lines"] = len(text.splitlines())
    try:
        if path.suffix == ".py":
            tree = ast.parse(text, filename=relative)
            row["checks"].append("Python AST")
            row["summary"] = (ast.get_docstring(tree) or "").split("\n")[0]
            row["wildcard_imports"] = [
                n.module for n in ast.walk(tree)
                if isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names)
            ]
        elif path.suffix == ".json":
            json.loads(text)
            row["checks"].append("JSON parse")
        elif path.suffix == ".toml":
            tomllib.loads(text)
            row["checks"].append("TOML parse")
        elif path.suffix == ".sh":
            result = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
            row["checks"].append("bash -n (not execution)")
            if result.returncode:
                row["errors"].append(result.stderr.strip())
        else:
            row["checks"].append("UTF-8 read and fingerprint")
    except (SyntaxError, ValueError) as error:
        row["errors"].append(str(error))
    return row


def inventory(root):
    paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")
    rows = [inspect_file(root, p) for p in paths if p]
    hashes = defaultdict(list)
    for row in rows:
        if "sha256" in row:
            hashes[row["sha256"]].append(row["path"])
    return dict(
        files=rows, counts=dict(Counter(row["category"] for row in rows)),
        error_count=sum(bool(row["errors"]) for row in rows),
        duplicate_groups=[ps for ps in hashes.values() if len(ps) > 1],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    report = inventory(ROOT)
    print(f"Read {len(report['files'])} tracked files; {report['error_count']} file errors")
    for name, count in sorted(report["counts"].items()):
        print(f"  {name}: {count}")
    for row in report["files"]:
        for error in row["errors"]:
            print(f"ERROR {row['path']}: {error}")
    print(f"Exact duplicate groups: {len(report['duplicate_groups'])} (report only)")
    for paths in report["duplicate_groups"]:
        print("  " + " = ".join(paths))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"File-by-file inventory: {args.json_out}")
    raise SystemExit(bool(report["error_count"]))


if __name__ == "__main__":
    main()
