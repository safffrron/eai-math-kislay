from __future__ import annotations

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_round23_roster_is_exactly_five_live_contenders() -> None:
    selector = load_script("67_select_round23.py")
    assert [row[0] for row in selector.ROSTER] == [
        "b_r18_jsd",
        "b_r13_base",
        "c_r18_tail",
        "c_r16_raw",
        "c_w01_block64",
    ]
    assert [row[1] for row in selector.ROSTER].count("B") == 2
    assert [row[1] for row in selector.ROSTER].count("C") == 3


def test_round23_physical_constants_match_archived_evidence() -> None:
    selector = load_script("67_select_round23.py")
    sizes = {candidate: charged for candidate, _band, charged in selector.ROSTER}
    r18 = json.loads(
        (ROOT / "experiments/rounds/r18_checkpoint_refinement/archived-summary.json").read_text()
    )
    r16 = json.loads(
        (ROOT / "experiments/rounds/r16_physical_causal/archived-summary.json").read_text()
    )
    week1 = json.loads(
        (ROOT / "submissions/week01_track1_40/results/week01-results.json").read_text()
    )
    assert sizes["b_r18_jsd"] == r18["candidates"]["b_postq_jsd_r8"]["bytes"]
    assert sizes["c_r18_tail"] == r18["candidates"]["c_nested_tail"]["bytes"]
    assert r18["candidates"]["c_nested_tail"]["tensor_bytes"] == 3_358_985_472
    assert sizes["c_r16_raw"] == r16["frontiers"]["C"]["bytes"]
    assert sizes["c_w01_block64"] == week1["artifact"]["disk_bytes"]


def test_round23_archived_selection_and_holdout_conflict_are_factual() -> None:
    archived = json.loads(
        (ROOT / "experiments/rounds/r23_week2_checkpoint/archived-summary.json").read_text()
    )
    assert archived["status"] == "complete"
    assert archived["completed_stages"] == 28
    assert archived["precommitted_selection"] == {
        "B": "b_r18_jsd",
        "C": "c_w01_block64",
    }
    candidates = archived["candidates"]
    assert candidates["c_w01_block64"]["checkpoint_accuracy"] == 0.929
    assert candidates["c_r18_tail"]["holdout_accuracy"] == 0.603
    contrast = archived["paired"]["c_w01_vs_r18_holdout"]
    assert contrast == {"selected_only": 1, "candidate_only": 8, "p": 0.039062}


def test_selection_key_uses_checkpoint_not_holdout() -> None:
    selector = load_script("67_select_round23.py")
    weaker = {
        "checkpoint": {
            "overall": {
                "accuracy": 0.90,
                "truncation_rate": 0.03,
                "accuracy_when_finished": 0.95,
            }
        },
        "charged_bytes": 10,
        "roster_order": 0,
        "holdout": {"overall": {"accuracy": 1.0}},
    }
    stronger = {
        "checkpoint": {
            "overall": {
                "accuracy": 0.91,
                "truncation_rate": 0.10,
                "accuracy_when_finished": 0.92,
            }
        },
        "charged_bytes": 20,
        "roster_order": 1,
        "holdout": {"overall": {"accuracy": 0.0}},
    }
    assert selector.selection_key(stronger) > selector.selection_key(weaker)


def test_round23_manifest_and_runner_contract() -> None:
    manifest = json.loads(
        (ROOT / "experiments/rounds/r23_week2_checkpoint/progress-manifest.json").read_text()
    )
    keys = [task["key"] for task in manifest["tasks"]]
    assert len(keys) == len(set(keys)) == 28
    assert keys[0] == "preflight"
    assert keys[-1] == "cleanup"
    assert keys.index("precommit") < keys.index("b_r13_holdout")
    runner = (ROOT / "scripts/run_round23.sh").read_text()
    assert 'HEARTBEAT_SECONDS="${ROUND23_HEARTBEAT_SECONDS:-1200}"' in runner
    assert '"$PYTHON" scripts/67_select_round23.py' in runner
    assert '"$PYTHON" scripts/67_select_round23.py --physical-only' in runner
    assert runner.index("scripts/67_select_round23.py") < runner.index("eval_one b_r13_holdout")
    assert "--max-new-tokens 32768" in runner
    assert "--repetition-penalty 1.20" in runner
    assert "--min-free-disk-gb 55" in runner
    # The R18 allocator's requested budget was 3,359,000,000, but the exact
    # realizable block allocation/tensor payload is 3,358,985,472 bytes.
    assert "--expected-tensor-bytes 3358985472" in runner
    assert "--expected-tensor-bytes 3359000000" not in runner


def test_week2_collector_requires_all_three_protocols() -> None:
    collector = load_script("68_collect_round23.py")
    assert collector.TIERS == ("gate", "checkpoint", "holdout")
    assert collector.EXPECTED_N == {"gate": 100, "checkpoint": 560, "holdout": 63}


def test_round23_setup_audits_physical_inputs_before_ready() -> None:
    setup = (ROOT / "scripts/setup_round23.sh").read_text()
    ready = setup.index("Round 23 setup passed")
    assert setup.index("--expected-tensor-bytes 3358985472") < ready
    assert setup.index("--expected-tensor-bytes 3349982464") < ready
    assert setup.index("--expected-tensor-bytes 3349966080") < ready
    assert setup.index("scripts/67_select_round23.py --physical-only") < ready
