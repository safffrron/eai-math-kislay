"""CPU-only orchestration test: fail a parallel build, then resume to completion."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


MOCK_PYTHON = r'''
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

args = sys.argv[1:]
if args and args[0] == "-c":
    raise SystemExit(subprocess.run([sys.executable, *args]).returncode)
script = Path(args[0]).name
argv = args[1:]
with Path("mock-calls.jsonl").open("a") as handle:
    handle.write(json.dumps({"script": script, "args": argv}) + "\n")

def option(name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default

def save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))

def recipe(value):
    return dict(zip(("mlp", "linear_attn", "full_attn", "embed"),
                    map(int, re.fullmatch(r"m(\d+)l(\d+)a(\d+)e(\d+)", value).groups())))

if script == "137_round34_runtime.py" or script == "134_select_round34.py":
    raise SystemExit(subprocess.run([sys.executable, args[0], *argv]).returncode)
if script == "49_round_progress.py" or script == "12_round8_preflight.py":
    raise SystemExit(0)
if script == "133_audit_round34_denominator.py":
    artifact = Path(option("--artifact"))
    save(option("--out"), {"ceiling_bytes": 1863965619, "artifact": {
        "sha256": "2b63ba3af765f54baf78536c0b46b4a8ccf9f6ac2b294001b7653e9069410091",
        "disk_bytes": artifact.stat().st_size, "eligible": True}})
elif script == "15_restore_submission.py":
    save(Path(option("--out")) / "artifact_restore.json", {"complete": True})
elif script == "51_capture_fisher_sensitivity.py":
    path = Path(option("--out")); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"immutable train-only moments")
    save(str(path) + ".json", {"complete": True})
elif script == "132_select_mixed_precision_plan.py":
    names = [f"model.language_model.layers.{i}.mlp.{p}"
             for i in range(32) for p in ("gate_proj", "up_proj", "down_proj")]
    plans = {}
    for count in (64, 72):
        plans[f"top_{count}"] = {"module_bits": {
            name: 4 if i < count else 3 for i, name in enumerate(names)}}
    save(option("--out"), {"source_sha256": hashlib.sha256(
        Path(option("--sensitivity")).read_bytes()).hexdigest(),
        "strategy": option("--strategy"), "plans": plans})
elif script == "07_make_checkpoint.py":
    save(Path(option("--out")) / "size_report.json", {
        "bits": recipe(option("--config")), "quant_config": option("--config")})
elif script == "10_build_gptq.py":
    out = Path(option("--out"))
    if os.environ.get("MOCK_FAIL_BUILD") == out.name:
        print("MOCK: intentional build interruption", file=sys.stderr)
        raise SystemExit(9)
    payload = {"bits": recipe(option("--config")),
               "gptq_components": ["mlp", "linear_attn"], "activation_order": "gar"}
    if option("--module-bit-plan"):
        bundle = json.loads(Path(option("--module-bit-plan")).read_text())
        payload["module_bit_plan"] = bundle["plans"][option("--module-bit-plan-name")]
        assert set(payload["module_bit_plan"]["module_bits"].values()) == {3, 4}
        assert len(payload["module_bit_plan"]["module_bits"]) == 96
        assert payload["bits"]["mlp"] == 4
    save(out / "experiment_config.json", payload)
elif script == "14_pack_submission.py":
    out = Path(option("--out")); out.parent.mkdir(parents=True, exist_ok=True)
    source = json.loads((Path(option("--gptq-model")) / "experiment_config.json").read_text())
    bits = source["bits"]
    config = f"m{bits['mlp']}l{bits['linear_attn']}a{bits['full_attn']}e{bits['embed']}"
    out.write_bytes(b"packed GPTQ artifact")
    rejected = out.stem == "attn11"
    save(str(out) + ".json", {"disk_bytes": 1900000000 if rejected else out.stat().st_size,
                             "recipe": config, "recipe_bits": bits,
                             "vocab_size": int(option("--vocab-size")),
                             "max_abs_repack_error": 0.0})
    save(str(out) + ".keep_ids.json", list(range(int(option("--vocab-size")))))
    if rejected:
        raise SystemExit(1)
elif script == "17_validate_artifact.py":
    assert Path(option("--artifact")).is_file()
elif script == "136_validate_round34_layout.py":
    save(option("--out"), {"valid": True, "bit_counts": {},
                           "actual_counts": {"mlp": 96, "linear_attn": 72, "total": 168}})
elif script == "03_merge_shards.py":
    pass
elif script == "135_collect_round34.py":
    print("MOCK ROUND 34 EVIDENCE")
elif script == "fake-eval":
    tag = option("--run-name")
    count = int(option("--limit"))
    snapshot = [json.loads(line) for line in Path(option("--examples-file")).read_text().splitlines()][:count]
    rate = .88
    for name, score in {"attn10": .91, "embed16": .88, "mlp4_v24k": .92,
                        "mix64_activation": .93, "mix64_fisher": .94,
                        "mix72_fisher": .90, "mix64_fisher_a9": .89}.items():
        if tag.startswith("b_" + name + "_"):
            rate = score
    correct = int(count * rate)
    rows = [{"example_id": row["example_id"], "correct": i < correct}
            for i, row in enumerate(snapshot)]
    out = Path("experiments/rounds") / option("--round") / tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "generations.jsonl").write_text("\n".join(map(json.dumps, rows)))
    save(out / "summary.json", {"overall": {
        "num_examples": count, "accuracy": correct / count,
        "parse_rate": .98, "truncation_rate": .04, "mean_generated_tokens": 8000}})
else:
    raise SystemExit("unhandled mock command: " + repr(args))
'''


def _prepare_mock_repo(path: Path) -> tuple[Path, dict[str, str]]:
    scripts = path / "scripts"
    scripts.mkdir()
    for name in ("run_round34.sh", "137_round34_runtime.py", "134_select_round34.py"):
        shutil.copy(ROOT / "scripts" / name, scripts / name)
    runner = scripts / "run_round34.sh"
    # The macOS workspace sandbox denies /dev/fd process substitution. Only
    # replace logging plumbing in the copy; every task/branch remains original.
    runner.write_text(runner.read_text().replace(
        'exec > >(tee -a "$LOG_DIR/runner.log") 2>&1',
        'exec >> "$LOG_DIR/runner.log" 2>&1',
    ))
    for name in ("setup_round34.sh",):
        target = scripts / name
        target.write_text("#!/usr/bin/env bash\nset -euo pipefail\nexit 0\n")
        target.chmod(0o755)
    sharded = scripts / "run_sharded.sh"
    sharded.write_text('#!/usr/bin/env bash\nset -euo pipefail\n"$ROUND34_PYTHON" fake-eval "$@"\n')
    sharded.chmod(0o755)
    shim = path / "mock-python"
    shim.write_text(f"#!{sys.executable}\n" + MOCK_PYTHON)
    shim.chmod(0o755)
    mock_bin = path / "mock-bin"
    mock_bin.mkdir()
    # Keep background heartbeat sleeps bounded in this CPU-only test; production
    # keeps the requested 30-minute cadence.
    sleeper = mock_bin / "sleep"
    sleeper.write_text(f'#!{sys.executable}\nimport time\ntime.sleep(0.02)\n')
    sleeper.chmod(0o755)
    snapshot_dir = path / "data/r27_reset"
    snapshot_dir.mkdir(parents=True)
    for name, count in (("gate", 100), ("checkpoint", 560), ("termination_dev", 60)):
        (snapshot_dir / f"{name}.jsonl").write_text("\n".join(
            json.dumps({"example_id": f"{name}-{i}"}) for i in range(count)
        ))
    (path / "data/traces.jsonl").write_text('{"problem":"train only"}\n')
    checkpoints = path / "checkpoints"
    checkpoints.mkdir()
    artifact = checkpoints / "r13_short_b_m3l4a8e8_body_token_zlib.ptz"
    artifact.write_bytes(b"retained R13")
    Path(str(artifact) + ".keep_ids.json").write_text("[]")
    source = checkpoints / "r14_qwen3.5_short2500"
    source.mkdir()
    (source / "config.json").write_text('{"model_type":"qwen3_5"}')
    environment = {**os.environ, "ROUND34_PYTHON": str(shim),
                   "PATH": str(mock_bin) + os.pathsep + os.environ["PATH"]}
    return scripts / "run_round34.sh", environment


def _calls(path: Path, script: str) -> list[dict]:
    return [row for row in map(json.loads, (path / "mock-calls.jsonl").read_text().splitlines())
            if row["script"] == script]


def test_round34_parallel_build_failure_resume_size_rejection_and_retention(tmp_path: Path) -> None:
    runner, env = _prepare_mock_repo(tmp_path)
    failed = subprocess.run(
        ["bash", str(runner), "2,3", "data/traces.jsonl"], cwd=tmp_path,
        env={**env, "MOCK_FAIL_BUILD": "mix64_fisher"}, capture_output=True, text=True, timeout=60,
    )
    assert failed.returncode != 0
    log_path = tmp_path / "experiments/rounds/r34_resolved_precision/logs/runner.log"
    assert "Build wave failed" in log_path.read_text(), failed.stderr + log_path.read_text()
    assert not (tmp_path / ".work/r34/round.complete").exists()
    assert (tmp_path / "checkpoints/r34/artifacts/attn10.ptz").exists()
    before = len(_calls(tmp_path, "07_make_checkpoint.py"))

    # A partial run may resume on different physical IDs, but an edited plan
    # must be rejected before any candidate can reuse stale build/eval state.
    plan_path = tmp_path / "checkpoints/r34/plans/fisher.json"
    original_plan = plan_path.read_text()
    changed_plan = json.loads(original_plan)
    first_module = next(iter(changed_plan["plans"]["top_64"]["module_bits"]))
    changed_plan["plans"]["top_64"]["module_bits"][first_module] = 3
    plan_path.write_text(json.dumps(changed_plan))
    changed = subprocess.run(
        ["bash", str(runner), "0,1", "data/traces.jsonl"], cwd=tmp_path,
        env=env, capture_output=True, text=True, timeout=30,
    )
    assert changed.returncode != 0
    assert "frozen plans/source contract changed" in log_path.read_text()
    assert len(_calls(tmp_path, "07_make_checkpoint.py")) == before
    plan_path.write_text(original_plan)

    resumed = subprocess.run(
        ["bash", str(runner), "0,1", "data/traces.jsonl"], cwd=tmp_path,
        env=env, capture_output=True, text=True, timeout=60,
    )
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr + log_path.read_text()
    assert (tmp_path / ".work/r34/round.complete").exists()
    physical = tmp_path / "experiments/rounds/r34_resolved_precision/physical"
    assert (physical / "attn11-size-rejected.json").exists()
    assert not (tmp_path / "checkpoints/r34/artifacts/attn11.ptz").exists()
    assert len(list((tmp_path / "checkpoints/r34/artifacts").glob("*.ptz"))) == 7
    assert not (tmp_path / "checkpoints/r34/restores").exists()
    assert not (tmp_path / "checkpoints/r34/sources").exists()
    assert not (tmp_path / "checkpoints/r34/gptq").exists()
    assert len(_calls(tmp_path, "07_make_checkpoint.py")) == before + 2
    eval_calls = _calls(tmp_path, "fake-eval")
    tags = [row["args"][row["args"].index("--run-name") + 1] for row in eval_calls]
    assert not any(tag.startswith("b_attn11_") for tag in tags)
    assert len([tag for tag in tags if tag.endswith("_term65")]) == 2
    assert len([tag for tag in tags if tag.endswith("_n560")]) == 5

    # A completed round is collection-only and must not rebuild or reevaluate.
    complete = subprocess.run(
        ["bash", str(runner), "0,1", "data/traces.jsonl"], cwd=tmp_path,
        env=env, capture_output=True, text=True, timeout=30,
    )
    assert complete.returncode == 0
    assert len(_calls(tmp_path, "fake-eval")) == len(eval_calls)
