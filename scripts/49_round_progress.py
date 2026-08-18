#!/usr/bin/env python3
"""Persistent weighted progress and ETA display for long experiment rounds."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path


DONE = {"done", "skipped"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("init", "start", "complete", "skip", "show"))
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--key")
    parser.add_argument("--reason", default="")
    return parser.parse_args()


def now() -> float:
    return time.time()


def iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat()


def duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"


def read(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(f"progress state does not exist: {path}")
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise SystemExit(f"invalid progress state: {path}")
    return value


def write(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    temporary.replace(path)


def initialize(state_path: Path, manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text())
    tasks = manifest.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise SystemExit("progress manifest must contain a non-empty tasks list")
    keys = [task.get("key") for task in tasks]
    if any(not key for key in keys) or len(keys) != len(set(keys)):
        raise SystemExit("progress manifest task keys must be non-empty and unique")
    if state_path.is_file():
        state = read(state_path)
        if state.get("version") != manifest.get("version"):
            raise SystemExit(
                "progress manifest changed for an existing run; move the old state "
                "or use the matching git revision"
            )
        return state
    started = now()
    state = {
        "version": manifest.get("version"),
        "round": manifest.get("round", "round"),
        "started_at": started,
        "started_at_iso": iso(started),
        "tasks": [
            {
                "key": task["key"],
                "label": task["label"],
                "expected_minutes": float(task.get("expected_minutes", 1)),
                "status": "pending",
            }
            for task in tasks
        ],
    }
    write(state_path, state)
    return state


def task_for(state: dict, key: str) -> dict:
    for task in state["tasks"]:
        if task["key"] == key:
            return task
    raise SystemExit(f"unknown progress task: {key}")


def update(state: dict, action: str, key: str, reason: str) -> None:
    task = task_for(state, key)
    stamp = now()
    # Resume paths deliberately revisit already completed setup/build stages.
    # Their original timing is evidence; do not overwrite it with the time at
    # which a later invocation happened to call `complete` or `skip` again.
    if task["status"] in DONE:
        return
    if action == "start":
        task["status"] = "running"
        task.setdefault("started_at", stamp)
        task["last_started_at"] = stamp
    elif action == "complete":
        task["status"] = "done"
        task["finished_at"] = stamp
    elif action == "skip":
        task["status"] = "skipped"
        task["finished_at"] = stamp
        task["reason"] = reason
    else:
        raise ValueError(action)


def display(state: dict) -> None:
    stamp = now()
    tasks = state["tasks"]
    total_weight = sum(float(task["expected_minutes"]) for task in tasks)
    complete_weight = sum(
        float(task["expected_minutes"]) for task in tasks if task["status"] in DONE
    )
    percent = 100.0 * complete_weight / total_weight
    finished = sum(task["status"] in DONE for task in tasks)
    active = [task for task in tasks if task["status"] == "running"]
    elapsed = stamp - float(state["started_at"])

    observed_actual = 0.0
    observed_expected = 0.0
    for task in tasks:
        if task["status"] != "done" or "started_at" not in task:
            continue
        observed_actual += float(task["finished_at"]) - float(task["started_at"])
        observed_expected += 60.0 * float(task["expected_minutes"])
    # A resumed/cache-hit setup stage can finish in seconds even though later
    # generation still takes days. Do not let that first cheap completion make
    # the ETA falsely optimistic; calibrate only after 15 minutes of observed
    # work have completed.
    scale = (
        observed_actual / observed_expected
        if observed_expected > 0 and observed_actual >= 15 * 60
        else 1.0
    )
    scale = min(4.0, max(0.25, scale))
    remaining_expected = sum(
        60.0 * float(task["expected_minutes"])
        for task in tasks
        if task["status"] not in DONE
    )
    eta = duration(remaining_expected * scale)

    label = str(state.get("round", "ROUND")).upper()
    print(
        f"[{label} PROGRESS] {percent:5.1f}% | {finished}/{len(tasks)} stages | "
        f"elapsed {duration(elapsed)} | ETA ~{eta}",
        flush=True,
    )
    if active:
        task = active[-1]
        active_for = stamp - float(task.get("last_started_at", task.get("started_at", stamp)))
        print(f"  active: {task['label']} ({duration(active_for)})", flush=True)
    else:
        pending = next((task for task in tasks if task["status"] == "pending"), None)
        if pending:
            print(f"  next:   {pending['label']}", flush=True)
        else:
            print("  complete", flush=True)


def main() -> None:
    args = parse_args()
    if args.action == "init":
        if args.manifest is None:
            raise SystemExit("init requires --manifest")
        state = initialize(args.state, args.manifest)
    else:
        state = read(args.state)
        if args.action != "show":
            if not args.key:
                raise SystemExit(f"{args.action} requires --key")
            update(state, args.action, args.key, args.reason)
            write(args.state, state)
    display(state)


if __name__ == "__main__":
    main()
