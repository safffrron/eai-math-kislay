"""Real collector + CPU-only finalization, including the production shared-count bug."""

import importlib.util
import json
from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.fixture
def completed(tmp_path):
    finalizer = script("138_finalize_round34.py")
    runtime = script("137_round34_runtime.py")
    collector = script("135_collect_round34.py")
    root, state, checkpoints, snapshots = [tmp_path / name for name in ("round", "state", "checkpoints", "snapshots")]
    manifest = json.loads((REPO / "experiments/rounds/r34_resolved_precision/progress-manifest.json").read_text())
    save(root / "progress-manifest.json", manifest)
    tracker = script("49_round_progress.py")
    progress = tracker.initialize(state / "progress.json", root / "progress-manifest.json")
    for task in progress["tasks"]:
        task["status"] = "running" if task["key"] == "collect" else "done"
        if task["key"] == "cleanup":
            task["status"] = "pending"
    tracker.write(state / "progress.json", progress)
    snapshots.mkdir()
    for name, n in (("gate", 100), ("checkpoint", 560), ("termination_dev", 60)):
        (snapshots / f"{name}.jsonl").write_text('\n'.join(json.dumps({"example_id": str(i)}) for i in range(n)))
    save(state / "invocation.json", {"snapshots": {p.name: runtime.digest(p) for p in snapshots.iterdir()}})
    save(root / "denominator-audit.json", {"ceiling_bytes": 1_863_965_619})
    for name in collector.CANDIDATES:
        artifact = checkpoints / "artifacts" / f"{name}.ptz"
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_bytes(name.encode())
        save(root / "physical" / f"{name}.json", {
            "ceiling_bytes": 1_863_965_619, "artifact": {
                "disk_bytes": artifact.stat().st_size, "sha256": runtime.digest(artifact),
                "eligible": True, "margin_bytes": 1_863_965_619 - artifact.stat().st_size,
                "percent_of_resolved_weights": .000001,
            },
        })
        save(root / "physical" / f"{name}-layout.json", {"valid": True, "bit_counts": {}})
        save(root / "physical" / f"{name}-packing.json", {})
    for name in ("sources", "gptq", "restores"):
        save(checkpoints / name / "temporary.json", {})

    def run(name, tier, count):
        # Includes gains, regressions and common failures, exercising all ID groups.
        rows = [{"example_id": str(i), "correct": i % (7 if name == "r13" else 9) != 0,
                 "response": f"{name} answer {i}", "predicted": "1", "finished": i % 10 != 0,
                 "num_generated_tokens": 10} for i in range(count)]
        save(root / f"b_{name}_{tier}" / "summary.json", {"overall": {
            "num_examples": count, "accuracy": sum(r["correct"] for r in rows) / count,
            "parse_rate": 1.0, "truncation_rate": .1, "mean_generated_tokens": 10,
        }})
        (root / f"b_{name}_{tier}" / "generations.jsonl").write_text('\n'.join(map(json.dumps, rows)))

    def select(tier, names, limit):
        scores = {name: json.loads((root / f"b_{name}_{tier}" / "summary.json").read_text())["overall"] for name in names}
        ranked = sorted(names)  # Equal synthetic scores; lexical tie breaker.
        save(root / f"live-selection-{tier}.json", {
            "eligible": names, "scores": scores, "selected": ranked[:limit], "ranking": ranked,
            "control": json.loads((root / f"b_r13_{tier}" / "summary.json").read_text())["overall"],
        })
        return ranked[:limit]

    run("r13", "n100", 100)
    for name in collector.CANDIDATES:
        run(name, "n30", 30)
        run(name, "n100", 100)
    promoted = select("n100", list(collector.CANDIDATES), 4)
    for name in ("r13", *promoted):
        run(name, "n560", 560)
    winners = select("n560", promoted, 1)
    for name in ("r13", *winners):
        run(name, "term65", 60)
    save(root / "logs" / "runner.log", "Traceback: historical collector error")
    return finalizer, (root, state, checkpoints, snapshots)


def test_real_collector_and_finalize_are_resumable_and_preserve_evidence(completed):
    finalizer, args = completed
    root, state, checkpoints, _ = args
    finalizer.finalize(*args)
    archive = json.loads((root / "live-archive.json").read_text())
    assert set(archive["failure_excerpts"]) == {"left_only_ids", "right_only_ids", "both_wrong_ids"}
    assert all(0 < len(rows) <= 2 for rows in archive["failure_excerpts"].values())
    assert "Historical log matches" in (root / "final-evidence.txt").read_text()
    assert (state / "round.complete").is_file()
    assert all(task["status"] == "done" for task in json.loads((state / "progress.json").read_text())["tasks"])
    assert (root / "b_r13_n560/generations.jsonl").is_file()
    assert len(list((checkpoints / "artifacts").glob("*.ptz"))) == 8
    assert not (checkpoints / "restores").exists()
    finalizer.finalize(*args)  # CPU-only retry after cleanup is also safe.


@pytest.mark.parametrize("damage", ["missing_run", "changed_artifact", "changed_snapshot", "unfinished", "selection", "incomplete_contract"])
def test_finalizer_fails_before_cleanup_on_incomplete_or_changed_evidence(completed, damage):
    finalizer, args = completed
    root, state, checkpoints, snapshots = args
    if damage == "missing_run":
        (root / "b_r13_term65/generations.jsonl").unlink()
    elif damage == "changed_artifact":
        (checkpoints / "artifacts/attn10.ptz").write_bytes(b"broken")
    elif damage == "changed_snapshot":
        (snapshots / "gate.jsonl").write_text('{}')
    elif damage == "unfinished":
        progress = json.loads((state / "progress.json").read_text())
        progress["tasks"][0]["status"] = "pending"
        save(state / "progress.json", progress)
    elif damage == "selection":
        selection = json.loads((root / "live-selection-n560.json").read_text())
        selection["selected"] = ["mlp4_v24k"]
        save(root / "live-selection-n560.json", selection)
    else:
        save(state / "invocation.json", {"snapshots": {}})
    with pytest.raises((ValueError, FileNotFoundError)):
        finalizer.finalize(*args)
    assert (checkpoints / "restores/temporary.json").exists()
    assert not (state / "round.complete").exists()


def test_collector_failure_never_cleans_or_overwrites_previous_evidence(completed, monkeypatch):
    finalizer, args = completed
    root, state, checkpoints, _ = args
    (root / "final-evidence.txt").write_text("original partial report")
    original = finalizer.script

    def broken_script(name):
        module = original(name)
        if name == "135_collect_round34.py":
            def fail():
                raise RuntimeError("injected report failure")
            module.main = fail
        return module

    monkeypatch.setattr(finalizer, "script", broken_script)
    with pytest.raises(RuntimeError, match="injected"):
        finalizer.finalize(*args)
    assert (root / "final-evidence.txt").read_text() == "original partial report"
    assert (checkpoints / "restores/temporary.json").exists()
    assert not (state / "round.complete").exists()


def test_finalize_dispatch_precedes_gpu_parsing():
    runner = (REPO / "scripts/run_round34.sh").read_text()
    assert runner.index("--finalize-only") < runner.index('GPU_IDS="${1:?')
    assert "scripts/138_finalize_round34.py" in runner


def test_reviewed_archive_counts_bytes_and_pairing_are_consistent():
    archive = json.loads((REPO / "experiments/rounds/r34_resolved_precision/archived-summary.json").read_text())
    assert len(archive["runs"]) == 24
    assert len(archive["physical"]) == 8
    assert archive["completed_stages_observed"] == 58
    for physical in archive["physical"].values():
        assert physical["disk_bytes"] + physical["margin_bytes"] == 1_863_965_619
        assert physical["fits_historical_ceiling"] == (physical["disk_bytes"] < 1_682_400_000)
    for name, report in archive["failure_reports"].items():
        run = archive["runs"][f"b_{name}_n560"]
        assert run["correct"] == report["correct"] == sum(
            round(source["accuracy"] * source["num_examples"]) for source in report["by_source"].values()
        )
        assert sum(report["categories"].values()) == run["num_examples"]
    collector = script("135_collect_round34.py")
    for key, paired in archive["paired"].items():
        candidate, _, tier = key.split(":")
        gain = archive["runs"][f"b_{candidate}_{tier}"]["correct"] - archive["runs"][f"b_r13_{tier}"]["correct"]
        assert gain == paired["candidate_only"] - paired["control_only"]
        assert paired["mcnemar_exact_p"] == collector.exact_mcnemar(paired["control_only"], paired["candidate_only"])
