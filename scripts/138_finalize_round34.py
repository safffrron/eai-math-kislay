#!/usr/bin/env python3
"""Finish saved Round-34 evidence and bounded retention, with no GPU work.

Use only after the generation stages have completed. Missing or altered saved
evidence fails closed before cleanup. This never reruns evaluation or training.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import sys
from pathlib import Path


ROUND = Path("experiments/rounds/r34_resolved_precision")
STATE = Path(".work/r34")
CHECKPOINTS = Path("checkpoints/r34")
SNAPSHOTS = Path("data/r27_reset")


def script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read(path):
    return json.loads(path.read_text())


def verify_saved_evidence(root=ROUND, state=STATE, checkpoints=CHECKPOINTS, snapshots=SNAPSHOTS):
    runtime = script("137_round34_runtime.py")
    candidates = script("135_collect_round34.py").CANDIDATES
    manifest = read(root / "progress-manifest.json")
    progress = read(state / "progress.json")
    expected_keys = {task["key"] for task in manifest["tasks"]}
    tasks = progress["tasks"]
    if (progress["version"] != manifest["version"] or len(tasks) != len(expected_keys)
            or {task["key"] for task in tasks} != expected_keys):
        raise ValueError("progress state does not match the frozen manifest")
    unfinished = [task["key"] for task in tasks if task["key"] not in {"collect", "cleanup"}
                  and task["status"] not in {"done", "skipped"}]
    if unfinished:
        raise ValueError(f"GPU/preparation work is unfinished: {unfinished}; use the normal runner")
    frozen_snapshots = read(state / "invocation.json")["snapshots"]
    if set(frozen_snapshots) != {"gate.jsonl", "checkpoint.jsonl", "termination_dev.jsonl"}:
        raise ValueError("incomplete snapshot contract")
    for name, sha in frozen_snapshots.items():
        if runtime.digest(snapshots / name) != sha:
            raise ValueError(f"frozen snapshot changed: {name}")
    denominator = read(root / "denominator-audit.json")
    if denominator["ceiling_bytes"] != 1_863_965_619:
        raise ValueError("unexpected Round-34 physical ceiling")
    eligible = []
    for name in candidates:
        rejected = root / "physical" / f"{name}-size-rejected.json"
        if rejected.exists():
            if read(rejected)["disk_bytes"] < denominator["ceiling_bytes"]:
                raise ValueError(f"invalid size rejection: {name}")
            continue
        report = read(root / "physical" / f"{name}.json")
        artifact = checkpoints / "artifacts" / f"{name}.ptz"
        detail = report["artifact"]
        if (report["ceiling_bytes"] != denominator["ceiling_bytes"]
                or not detail["eligible"]
                or not artifact.stat().st_size == detail["disk_bytes"] < report["ceiling_bytes"]
                or runtime.digest(artifact) != detail["sha256"]):
            raise ValueError(f"physical artifact changed or invalid: {name}")
        if not read(root / "physical" / f"{name}-layout.json")["valid"]:
            raise ValueError(f"invalid packed layout: {name}")
        read(root / "physical" / f"{name}-packing.json")
        eligible.append(name)
        print(f"saved artifact hash/size/layout verified: {name}", flush=True)
    verified = []

    def verify(name, tier, snapshot, count):
        run = root / f"b_{name}_{tier}"
        verified.append(runtime.verify_eval(run, snapshots / snapshot, count))

    def selection(tier, names, count):
        frozen = read(root / f"live-selection-{tier}.json")
        scores = {name: read(root / f"b_{name}_{tier}" / "summary.json")["overall"] for name in names}
        control = read(root / f"b_r13_{tier}" / "summary.json")["overall"]
        ranked = sorted(names, key=lambda name: (
            -scores[name]["accuracy"], -scores[name]["parse_rate"],
            scores[name]["truncation_rate"], scores[name]["mean_generated_tokens"], name,
        ))
        if (frozen["eligible"] != names or frozen["scores"] != scores
                or frozen["control"] != control or frozen["ranking"] != ranked
                or frozen["selected"] != ranked[:count]):
            raise ValueError(f"frozen selection no longer matches saved evidence: {tier}")
        return frozen["selected"]

    verify("r13", "n100", "gate.jsonl", 100)
    for name in eligible:
        verify(name, "n30", "gate.jsonl", 30)
        verify(name, "n100", "gate.jsonl", 100)
    promoted = selection("n100", eligible, 4)
    for name in ("r13", *promoted):
        verify(name, "n560", "checkpoint.jsonl", 560)
    winners = selection("n560", promoted, 1)
    for name in ("r13", *winners):
        verify(name, "term65", "termination_dev.jsonl", 60)
    print(f"saved evaluation populations/accuracies verified: {len(verified)} runs", flush=True)
    return progress


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def finalize(root=ROUND, state=STATE, checkpoints=CHECKPOINTS, snapshots=SNAPSHOTS):
    print("ROUND 34 / CPU-ONLY FINALIZATION: no GPU initialization, rebuilds or evaluation", flush=True)
    progress = verify_saved_evidence(root, state, checkpoints, snapshots)
    tracker = script("49_round_progress.py")
    collector = script("135_collect_round34.py")
    collector.ROOT = root
    runtime = script("137_round34_runtime.py")
    tracker.update(progress, "start", "collect", "")
    tracker.write(state / "progress.json", progress)
    # Preserve the earlier partial evidence file until the collector succeeds.
    temporary = root / "final-evidence.txt.tmp"
    with temporary.open("w") as handle, contextlib.redirect_stdout(Tee(sys.stdout, handle)):
        collector.main()
    temporary.replace(root / "final-evidence.txt")
    tracker.update(progress, "complete", "collect", "")
    tracker.update(progress, "start", "cleanup", "")
    tracker.write(state / "progress.json", progress)
    for name in ("sources", "gptq", "restores"):
        runtime.prune(checkpoints / name, checkpoints)
    tracker.update(progress, "complete", "cleanup", "")
    tracker.write(state / "progress.json", progress)
    (state / "round.complete").touch()
    tracker.display(progress)
    print("ROUND 34 COMPLETE; physical artifacts, plans, reports and raw generations retained.")


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("usage: python scripts/138_finalize_round34.py")
    try:
        finalize()
    except (ValueError, KeyError, OSError) as exc:
        raise SystemExit(f"FINALIZATION STOPPED: {exc}. No GPU work was launched.") from exc
