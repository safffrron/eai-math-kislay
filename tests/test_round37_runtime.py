"""Real protocol/data/collector wiring with simulated expensive GPU operations."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from eaimath.frontier37 import ARMS, POLICIES, STOP_TOKEN_IDS, atomic_json, sha256

REPO = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_exact_vllm_ids_survive_scoring_and_serialization(monkeypatch, tmp_path):
    from eaimath.data import MathExample
    from eaimath.evaluate import run_eval_vllm, save_results
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["enable_thinking"] is True
            return "<think>"
    class Engine:
        def generate(self, prompts, params):
            return [SimpleNamespace(prompt_token_ids=[7, 8], outputs=[SimpleNamespace(
                text="\\boxed{2}", token_ids=[31, 32, 248046], finish_reason="stop")])]
    class Sampling:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=object, SamplingParams=Sampling))
    predictions, _ = run_eval_vllm("unused", Tokenizer(), [MathExample(
        example_id="x", problem="1+1?", answer="2", source="test")],
        record_token_ids=True, enable_thinking=True, llm=Engine())
    assert predictions[0].generated_token_ids[-1] == 248046
    out = save_results(tmp_path, run_name="exact", config={}, predictions=predictions)
    row = json.loads((out / "generations.jsonl").read_text())
    assert row["prompt_token_ids"] == [7, 8]
    assert row["generated_token_ids"] == [31, 32, 248046]
    assert row["num_generated_tokens"] == 3 and row["correct"]


def test_verifier_rejects_conflicting_shard_headers(tmp_path):
    select = script("156_select_round37")
    snapshot = tmp_path / "examples.jsonl"
    write_rows(snapshot, [{"example_id": "one"}])
    config = {"backend": "vllm", "max_new_tokens": 32768, "seed": 3704,
              **POLICIES["ta"], "stop_token_ids": list(STOP_TOKEN_IDS),
              "enable_thinking": True, "examples_sha256": sha256(snapshot)}
    write_rows(tmp_path / "r34_gate_ta/generations.jsonl", [{"example_id": "one", "correct": True}])
    atomic_json(tmp_path / "r34_gate_ta/summary.json", {"config": config, "overall": {"accuracy": 1.}})
    atomic_json(tmp_path / "r34_gate_ta_shard1of2/summary.json", {"config": {**config, "seed": 1}})
    with pytest.raises(ValueError, match="shard contract mismatch"):
        select.verify(tmp_path, "r34_gate_ta", snapshot, 1, "ta", 3704)


def test_failure_taxonomy_respects_a_stop_on_the_final_allowed_token():
    collect = script("157_collect_round37")
    assert collect.failure_kind({"correct": False, "finished": True, "num_generated_tokens": 32768,
                                 "predicted": "2", "response": "wrong completed answer"}) == "finished_wrong"


def test_runner_interruption_resume_and_full_evidence_pipeline(tmp_path, monkeypatch):
    runner = script("158_run_round37")
    prepare = script("152_prepare_round37")
    collector = script("157_collect_round37")
    monkeypatch.chdir(tmp_path)
    evidence = tmp_path / "experiments/rounds/r37_hart_checkpoint/revision2"
    root, data = tmp_path / "checkpoints/r37/revision2", tmp_path / "data/r37/revision2"
    for mod in (runner, collector):
        monkeypatch.setattr(mod, "ROOT", root)
        monkeypatch.setattr(mod, "DATA", data)
        monkeypatch.setattr(mod, "EVIDENCE", evidence)
    monkeypatch.setattr(runner, "STATE", tmp_path / ".work/r37/revision2")
    for select in (runner.SELECT, collector.SELECT):
        monkeypatch.setattr(select, "DATA", data)
    audits = tuple((suite, data / "hard_audit235.jsonl" if suite.startswith("rimo") else snapshot, n, seed)
                   for suite, snapshot, n, seed in runner.AUDITS)
    monkeypatch.setattr(runner, "AUDITS", audits)
    monkeypatch.setattr(collector, "AUDITS", audits)

    for name, n in (("data/r27_reset/gate.jsonl", 100), ("data/r27_reset/checkpoint.jsonl", 560),
                    ("data/r36/rimo335.jsonl", 335), ("data/r36/contest63.jsonl", 63)):
        write_rows(Path(name), [{"example_id": f"{name}-{i}", "problem": f"{name} problem {i}",
                               "answer": "1", "source": "test"} for i in range(n)])
    write_rows(Path("data/traces.jsonl"), [{"problem": f"training problem {i}", "answer": "1",
                                         "completion": "correct derivation " * 16} for i in range(400)])
    for artifact in (runner.R34, runner.R13, runner.XGDN):
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_bytes(b"fake physical weights " + artifact.name.encode())
        atomic_json(Path(str(artifact) + ".keep_ids.json"), [*range(128), 248044, 248046])
    runner.SOURCE.mkdir(parents=True, exist_ok=True)
    (runner.SOURCE / "model.safetensors").write_bytes(b"fake teacher")
    atomic_json(runner.SOURCE / "config.json", {"model_type": "qwen3_5"})
    runner.R18_ADAPTER.mkdir(parents=True, exist_ok=True)
    (runner.R18_ADAPTER / "adapter_model.safetensors").write_bytes(b"retained adapter")
    atomic_json(runner.R18_ADAPTER / "adapter_config.json", {"r": 8})
    calls, interrupted = [], set()

    def option(argv, flag):
        return argv[argv.index(flag) + 1]

    def train(self):
        for name in ARMS:
            if f"train-{name}" in self.state["complete"]:
                continue
            path = root / "adapters" / name
            path.mkdir(parents=True, exist_ok=True)
            (path / "adapter_model.safetensors").write_bytes(b"new adapter")
            atomic_json(path / "adapter_config.json", {"r": ARMS[name]["rank"]})
            atomic_json(path / "training_report.json", {
                "selected_step": 0 if name == "gdn_kd_r16" else 1, "optimizer_steps": 1,
                "selected_validation": .1, "trainable_parameters": 32,
                "initial_validation": {"total": .2}, "stored_bf16_validation": {"total": .1},
                "merged_bf16_validation": {"total": .1}, "merge_effect": {"changed_parameters": 32},
                "metrics": [{"step": 1, "train_total": .2, "gradient_norm": .1,
                             "validation": {"total": .1}}]})
            self.mark(f"train-{name}")

    def untracked(self, argv, log):
        out = Path(option(argv, "--out"))
        out.mkdir(parents=True, exist_ok=True)
        (out / "model.safetensors").write_bytes(b"fake restored weights")

    def evaluate_fake(argv):
        assert "--enable-thinking" in argv
        assert option(argv, "--gpu-memory-utilization") == ".92"
        assert option(argv, "--max-new-tokens") == 32768
        tag = option(argv, "--run-name")
        snapshot = Path(option(argv, "--examples-file"))
        examples = prepare.jsonl(snapshot)
        policy = tag.rsplit("_", 1)[-1]
        n = len(examples)
        is_training = "_train_" in tag
        if is_training:
            assert "--record-token-ids" in argv
        candidate = next(name for name in sorted(runner.ALL, key=len, reverse=True) if tag.startswith(name + "_"))
        hard = any(value in tag for value in ("harddev", "rimo", "contest"))
        rate = .44 if hard else .90
        if candidate == "lookahead_all_r8":
            rate = .68 if hard else .91
        elif candidate == "x_gdn":
            rate = .60 if hard else .92
        elif candidate == "hart_joint_r8":
            rate = .50 if hard else .95
        count = round(n * rate)
        rows = []
        for i, ex in enumerate(examples):
            correct = i < count
            ids = list(range(10, 90)) + [248046] if correct else list(range(10, 90))
            rows.append({"example_id": ex["example_id"], "correct": correct, "finished": correct,
                         "response": "\\boxed{1}" if correct else "unfinished reasoning",
                         "predicted": "1" if correct else None, "num_generated_tokens": len(ids),
                         "num_prompt_tokens": 8, "source": ex["source"], "gold": "1",
                         "prompt_token_ids": list(range(2, 10)) if is_training else None,
                         "generated_token_ids": ids if is_training else None})
        directory = evidence / tag
        write_rows(directory / "generations.jsonl", rows)
        config = {"backend": "vllm", "max_new_tokens": 32768, "seed": option(argv, "--seed"),
                  **POLICIES[policy], "stop_token_ids": list(STOP_TOKEN_IDS),
                  "enable_thinking": True, "record_token_ids": is_training,
                  "examples_sha256": sha256(snapshot)}
        atomic_json(directory / "summary.json", {"config": config, "overall": {
            "accuracy": count / n, "num_examples": n, "parse_rate": count / n,
            "truncation_rate": 1 - count / n, "mean_generated_tokens": 80}})

    def command(self, key, argv, gpu=None):
        calls.append(key)
        if key == "harddev-lookahead_all_r8-ta" and not interrupted:
            interrupted.add(key)
            raise RuntimeError("simulated GPU interruption before successful merge")
        if key in {"preflight", "production-prefix-audit"}:
            return
        if key == "snapshot":
            prepare.snapshot(self.args.traces, data, 384, 3701)
        elif key == "windows":
            prepare.windows(data, [evidence / f"r34_train_{p}" / "generations.jsonl" for p in POLICIES],
                            str(runner.SOURCE), 320)
        elif key == "teacher-cache":
            atomic_json(root / "teacher-cache/complete.json", {"records": 320})
        elif key == "codec":
            atomic_json(evidence / "codec.json", {"source": str(runner.R34), "source_sha256": sha256(runner.R34),
                "best": {"name": "current_zlib6", "bytes": 100}, "selected_artifact": None})
        elif key.startswith("physical-"):
            atomic_json(Path(option(argv, "--out")), {"total_bytes": 100, "margin_bytes": 1000})
        elif key == "screen":
            runner.SELECT.screen(evidence)
        elif key == "nominate":
            runner.SELECT.nominate(evidence)
        elif key == "finalize":
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                collector.collect(evidence)
            (self.logs / "finalize.log").write_text(stream.getvalue())
        elif str(argv[0]) == "bash" and argv[1] == "scripts/run_sharded.sh":
            evaluate_fake(argv)
        else:
            raise AssertionError((key, argv))

    def subprocess_stub(argv, **kwargs):
        assert Path(str(argv[1])).name in {"12_round8_preflight.py", "03_merge_shards.py"}, argv
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(runner.Runner, "run_unmarked", command)
    monkeypatch.setattr(runner.Runner, "run_parallel_training", train)
    monkeypatch.setattr(runner.Runner, "call_untracked", untracked)
    monkeypatch.setattr(runner.subprocess, "run", subprocess_stub)
    args = SimpleNamespace(gpus="2,3", traces=Path("data/traces.jsonl"), finalize_only=False)
    r = runner.Runner(args)
    assert len(r.tasks) == len(set(r.tasks)) == 109
    with pytest.raises(RuntimeError, match="simulated GPU"):
        r.execute()
    assert "harddev-lookahead_all_r8-ta" not in r.state["complete"]
    assert "teacher-cache" in r.state["complete"]
    assert "UNCHANGED_STEP_ZERO" in (evidence / "physical/gdn_kd_r16.json").read_text()
    resumed = runner.Runner(SimpleNamespace(**{**vars(args), "gpus": "0,1"}))
    resumed.execute()
    assert len(resumed.state["complete"]) == 109
    assert calls.count("rollout-ta") == calls.count("rollout-qwen") == 1
    assert calls.count("teacher-cache") == 1
    assert calls.count("harddev-lookahead_all_r8-ta") == 2
    assert not any("gdn_kd_r16" in key for key in calls if key.startswith(("gate-", "main-", "harddev-")))
    nomination = json.loads((evidence / "nomination.json").read_text())
    assert nomination["selected"] == ["lookahead_all_r8"], "hard-dev gain must outrank an easy-benchmark gain"
    archive = json.loads((evidence / "archived-summary.json").read_text())
    assert archive["status"] == "COMPLETE" and archive["frontier_decision"]["promote"]
    assert archive["replicated_pairs"]["x_gdn/rimo235"]["unique_questions"] == 235
    assert len(archive["hard_audit"]["lookahead_all_r8"]) == 4
    assert not (root / "restores").exists()
    assert (root / "adapters/lookahead_all_r8/adapter_model.safetensors").exists()
    # GPU identities may change but the sharding count is a frozen contract.
    changed = runner.Runner(SimpleNamespace(**{**vars(args), "gpus": "0"}))
    with pytest.raises(ValueError, match="same GPU count"):
        changed.freeze()
