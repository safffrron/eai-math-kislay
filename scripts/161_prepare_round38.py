#!/usr/bin/env python3
"""Freeze new training population and an operationally fresh Omni-MATH-2 audit."""
import argparse
import random
import re
from collections import defaultdict
from pathlib import Path

from eaimath.frontier38 import DATA, atomic_json, read_rows, sha, write_rows


def tokens(text):
    return [t for t in re.findall(r"[a-z]+|\d+|[^\s\w]", str(text).lower().replace("\\left", "").replace("\\right", ""))
            if t not in {",", ".", ":", ";"}]


class Exclusion:
    def __init__(self):
        self.index = defaultdict(set)
        self.sets = []

    def shingles(self, text):
        seq = tokens(text)
        return {tuple(seq[i:i+5]) for i in range(max(1, len(seq)-4))}

    def contains(self, text):
        s = self.shingles(text)
        candidates = set().union(*(self.index[x] for x in s)) if s else set()
        return any(len(s & self.sets[i]) / max(1, min(len(s), len(self.sets[i]))) >= .7 for i in candidates)

    def add(self, text):
        s = self.shingles(text)
        i = len(self.sets)
        self.sets.append(s)
        for x in s:
            self.index[x].add(i)


def balanced(rows, n, seed):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for row in rows:
        groups[str(row["metadata"]["topic"]) + str(int(row["metadata"]["difficulty"]))].append(row)
    for values in groups.values():
        rng.shuffle(values)
    result = []
    while len(result) < n and groups:
        for key in sorted(list(groups)):
            result.append(groups[key].pop())
            if not groups[key]:
                del groups[key]
            if len(result) == n:
                break
    if len(result) != n:
        raise ValueError(f"only {len(result)} eligible rows, need {n}")
    return result


def main():
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from math_verify import parse
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces", type=Path, default=Path("data/traces.jsonl"))
    args = parser.parse_args()
    if (DATA / "manifest.json").exists():
        import json
        manifest = json.loads((DATA / "manifest.json").read_text())
        assert all(sha(Path(p)) == h for p, h in manifest["files"].items()), "frozen data changed"
        print("R38 immutable population already frozen")
        return
    DATA.mkdir(parents=True, exist_ok=True)
    exclusion = Exclusion()
    history = {}
    # Source snapshots only: never load enormous generation token archives.
    for path in sorted(Path("data").rglob("*.jsonl")):
        if DATA in path.parents or path.stat().st_size > 100_000_000:
            continue
        for row in read_rows(path):
            problem = row.get("problem") or row.get("question")
            if problem:
                exclusion.add(problem)
        history[str(path)] = sha(path)
    if args.traces.is_file() and str(args.traces) not in history:
        for row in read_rows(args.traces):
            if problem := row.get("problem", row.get("question")):
                exclusion.add(problem)
        history[str(args.traces)] = sha(args.traces)
    # Save the selected revision before download; a interrupted download is safe
    # to redo, and the first completed manifest freezes all subsequent resumes.
    revision_path = DATA / "source-revisions.json"
    if revision_path.exists():
        import json
        revisions = json.loads(revision_path.read_text())
    else:
        revisions = {repo: HfApi().dataset_info(repo).sha for repo in
                     ("zwhe99/DeepMath-103K", "martheballon/Omni-MATH-2")}
        atomic_json(revision_path, revisions)
    omni = load_dataset("martheballon/Omni-MATH-2", revision=revisions["martheballon/Omni-MATH-2"], split="train")
    eligible = []
    for row in omni:
        if row.get("tags") or re.search(r"aime|hmmt|math.?500", str(row.get("source", "")), re.I):
            continue
        answer = str(row["answer"])
        if not parse("$" + answer + "$") or exclusion.contains(row["problem"]):
            continue
        eligible.append({"example_id": f"omni2:{row['id']}", "problem": row["problem"],
                         "answer": answer, "source": "Omni-MATH-2",
                         "metadata": {"difficulty": float(row["difficulty"]), "topic": str(row["domain"]),
                                      "original_source": row.get("source"), "revision": revisions["martheballon/Omni-MATH-2"]}})
    audit = balanced(eligible, 400, 3801)
    for row in audit:
        exclusion.add(row["problem"])
    deep = load_dataset("zwhe99/DeepMath-103K", revision=revisions["zwhe99/DeepMath-103K"], split="train")
    eligible = []
    for i, row in enumerate(deep):
        if not 5.5 <= float(row["difficulty"]) <= 8.5 or exclusion.contains(row["question"]):
            continue
        eligible.append({"example_id": f"deepmath:{i}", "problem": row["question"],
                         "answer": str(row["final_answer"]), "source": "DeepMath-103K",
                         "solutions": [row[f"r1_solution_{j}"] for j in (1, 2, 3)],
                         "metadata": {"difficulty": float(row["difficulty"]), "topic": row["topic"],
                                      "revision": revisions["zwhe99/DeepMath-103K"]}})
    # Remove near duplicates within the final training population as well.
    pool = balanced(eligible, min(len(eligible), 8192), 3802)
    selected = []
    for row in pool:
        if not exclusion.contains(row["problem"]):
            exclusion.add(row["problem"])
            selected.append(row)
            if len(selected) == 1600:
                break
    if len(selected) < 1600:
        raise RuntimeError("insufficient nonduplicate training population")
    files = {"omni_dev100.jsonl": audit[:100], "omni_audit300.jsonl": audit[100:],
             "b_train1024.jsonl": selected[:1024], "a_train512.jsonl": selected[1024:1536],
             "a_val64.jsonl": selected[1536:]}
    for name, rows in files.items():
        write_rows(DATA / name, rows)
    atomic_json(DATA / "manifest.json", {"revisions": revisions, "historical_exclusions": history,
        "files": {str(DATA / name): sha(DATA / name) for name in files},
        "counts": {name: len(rows) for name, rows in files.items()},
        "warning": "Operationally fresh, not certified pretraining-clean; lexical overlap filtering is not semantic decontamination."})
    print("R38 data frozen: 1024 repair problems, 512 A training, 64 A validation, 100 dev / 300 sealed audit")


if __name__ == "__main__":
    main()
