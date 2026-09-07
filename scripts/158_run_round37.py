#!/usr/bin/env python3
"""Crash-resumable multi-GPU Round-37 checkpoint orchestrator.

The parent process never initializes CUDA.  Long training arms run one model
per supplied physical GPU; generation uses data-parallel vLLM shards at 92%
memory utilization.  A rerun with the same GPU count resumes exact contracts.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from eaimath.frontier37 import (
    ALL,
    ARMS,
    AUDITS,
    CEILING,
    CONTROLS,
    DATA,
    EVIDENCE,
    MAX_NEW_TOKENS,
    POLICIES,
    R13,
    R18_ADAPTER,
    R34,
    REVISION,
    ROOT,
    ROUND,
    SOURCE,
    STOP_TOKEN_IDS,
    TRAINED,
    XGDN,
    atomic_json,
    sha256,
)


STATE = Path(".work/r37/revision2")
CHILDREN: set[subprocess.Popen] = set()


def load_module(name: str):
    path = Path("scripts") / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SELECT = load_module("156_select_round37")


def stop(signum, _frame) -> None:
    for child in list(CHILDREN):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGTERM)
    deadline = time.monotonic() + 10
    while any(child.poll() is None for child in CHILDREN) and time.monotonic() < deadline:
        time.sleep(0.1)
    for child in list(CHILDREN):
        if child.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)
    raise KeyboardInterrupt(
        f"Round 37 stopped cleanly on signal {signum}; rerun the identical command"
    )


class Runner:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.gpus = args.gpus.split(",")
        self.logs = EVIDENCE / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        STATE.mkdir(parents=True, exist_ok=True)
        self.state_file = STATE / "progress.json"
        self.tasks = [
            "preflight",
            "snapshot",
            "codec",
            "restore-training-base",
            "production-prefix-audit",
            "rollout-ta",
            "rollout-qwen",
            "windows",
            "teacher-cache",
            *[f"train-{name}" for name in TRAINED],
            *[f"physical-{name}" for name in ALL],
            *[f"gate-{name}-{policy}" for name in ALL for policy in POLICIES],
            *[f"harddev-{name}-ta" for name in ALL],
            "screen",
            *[f"main-{name}-{policy}" for name in ALL for policy in POLICIES],
            "nominate",
            *[f"audit-{name}-{suite}" for name in ALL for suite, _, _, _ in AUDITS],
            "finalize",
            "cleanup",
        ]
        self.state = (
            json.loads(self.state_file.read_text())
            if self.state_file.exists()
            else {"complete": {}, "started": time.time()}
        )
        self.env = dict(os.environ)
        self.env.pop("CUDA_VISIBLE_DEVICES", None)
        self.env.update(
            VLLM_ENABLE_V1_MULTIPROCESSING="0",
            EAIMATH_LOG_DIR=str(self.logs),
            PYTHONUNBUFFERED="1",
            OMP_NUM_THREADS="8",
            MKL_NUM_THREADS="8",
        )
        self.env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + self.env.get("PATH", "")

    def progress(self, active: str | None = None) -> None:
        done = len(self.state["complete"])
        elapsed = (time.time() - self.state["started"]) / 3600
        suffix = f" | active: {active}" if active else ""
        print(
            f"[R37 PROGRESS] {100*done/len(self.tasks):5.1f}% | {done}/{len(self.tasks)} stages "
            f"| elapsed {elapsed:.1f}h{suffix}",
            flush=True,
        )

    def mark(self, key: str, status: str = "done") -> None:
        if key not in self.tasks:
            raise KeyError(f"unknown Round-37 stage: {key}")
        self.state["complete"][key] = status
        atomic_json(self.state_file, self.state)
        self.progress()

    def reset(self, key: str) -> None:
        if key in self.state["complete"]:
            del self.state["complete"][key]
            atomic_json(self.state_file, self.state)

    def launch(self, argv: list, log: Path, gpu: str | None = None) -> subprocess.Popen:
        env = dict(self.env)
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        handle = log.open("a")
        handle.write(
            f"\n===== R37 invocation {time.strftime('%Y-%m-%dT%H:%M:%S%z')} =====\n"
            + repr([str(value) for value in argv])
            + "\n"
        )
        handle.flush()
        child = subprocess.Popen(
            [str(value) for value in argv],
            stdout=handle,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        child._round37_handle = handle  # type: ignore[attr-defined]
        CHILDREN.add(child)
        return child

    def finish(self, child: subprocess.Popen) -> None:
        CHILDREN.discard(child)
        child._round37_handle.close()  # type: ignore[attr-defined]

    def run(self, key: str, argv: list, gpu: str | None = None) -> None:
        if key in self.state["complete"]:
            return
        self.run_unmarked(key, argv, gpu)
        self.mark(key)

    def run_unmarked(self, label: str, argv: list, gpu: str | None = None) -> None:
        """Run a process without committing a stage before post-run validation.

        Generation is only complete after shard merge and contract verification.
        Keeping that transaction outside ``run`` prevents an interruption in the
        merge window from leaving a false completed stage.
        """
        log = self.logs / f"{label}.log"
        print(f"[R37] active: {label}; log={log}", flush=True)
        self.progress(label)
        child = self.launch(argv, log, gpu)
        last = time.monotonic()
        while child.poll() is None:
            time.sleep(1)
            if time.monotonic() - last >= 1800:
                print(f"[R37 heartbeat] {label} still active; see {log}", flush=True)
                last = time.monotonic()
        self.finish(child)
        if child.returncode:
            print("\n".join(log.read_text(errors="replace").splitlines()[-80:]), flush=True)
            raise RuntimeError(
                f"{label} failed with exit {child.returncode}; outputs retained; rerun the identical command"
            )

    def run_parallel_training(self) -> None:
        pending = [name for name in TRAINED if f"train-{name}" not in self.state["complete"]]
        while pending:
            batch = pending[: len(self.gpus)]
            active = {}
            for name, gpu in zip(batch, self.gpus):
                key = f"train-{name}"
                argv = [
                    sys.executable,
                    "scripts/155_train_round37.py",
                    name,
                    "--model",
                    ROOT / "restores/r34",
                    "--device",
                    "cuda:0",
                    "--seed",
                    "3703",
                ]
                log = self.logs / f"{key}.log"
                print(f"[R37] launching {name} on physical GPU {gpu}; log={log}", flush=True)
                active[name] = self.launch(argv, log, gpu)
            last = time.monotonic()
            failed = []
            while active:
                for name, child in list(active.items()):
                    if child.poll() is None:
                        continue
                    self.finish(child)
                    if child.returncode:
                        failed.append(name)
                    else:
                        self.mark(f"train-{name}")
                    del active[name]
                if active:
                    time.sleep(2)
                    if time.monotonic() - last >= 1800:
                        print(
                            "[R37 heartbeat] training active: " + ", ".join(sorted(active)),
                            flush=True,
                        )
                        last = time.monotonic()
            if failed:
                for name in failed:
                    log = self.logs / f"train-{name}.log"
                    print(f"--- tail: {log} ---")
                    print("\n".join(log.read_text(errors="replace").splitlines()[-80:]))
                raise RuntimeError(
                    f"training arms failed: {failed}; successful arms are retained and exact rerun resumes"
                )
            pending = pending[len(batch) :]

    def freeze(self) -> None:
        files = [
            R34,
            Path(str(R34) + ".keep_ids.json"),
            XGDN,
            Path(str(XGDN) + ".keep_ids.json"),
            R13,
            Path(str(R13) + ".keep_ids.json"),
            R18_ADAPTER / "adapter_model.safetensors",
            R18_ADAPTER / "adapter_config.json",
            Path("data/r27_reset/gate.jsonl"),
            Path("data/r27_reset/checkpoint.jsonl"),
            Path("data/r36/rimo335.jsonl"),
            Path("data/r36/contest63.jsonl"),
            DATA / "rollout.jsonl",
            DATA / "hard_dev100.jsonl",
            DATA / "hard_audit235.jsonl",
            self.args.traces,
        ]
        from eaimath.frontier36 import resolve_safetensor_files
        files.extend(resolve_safetensor_files(SOURCE))
        files.extend(sorted(p for p in SOURCE.glob("*") if p.suffix in {".json", ".jinja"}))
        contract = {
            "format": "eaimath-r37-run-contract-v2",
            "revision": REVISION,
            "files": {str(path): sha256(path) for path in files},
            "gpu_count": len(self.gpus),
            "ceiling_bytes": CEILING,
            "max_new_tokens": MAX_NEW_TOKENS,
            "vllm_gpu_memory_utilization": 0.92,
            "policies": POLICIES,
            "arms": ARMS,
            "enable_thinking": True,
            "training_token_ids": "exact prompt and completion IDs from vLLM",
            "seeds": {
                "rollout_ta": 3701,
                "rollout_qwen": 3702,
                "gate": 3704,
                "checkpoint": 3705,
                "harddev": 3708,
                **{suite: seed for suite, _, _, seed in AUDITS},
            },
        }
        path = STATE / "contract.json"
        if path.exists() and json.loads(path.read_text()) != contract:
            previous = json.loads(path.read_text())
            if previous.get("gpu_count") != contract["gpu_count"]:
                raise ValueError(
                    f"Round 37 was frozen for {previous.get('gpu_count')} GPUs; resume with the same "
                    "GPU count (the physical IDs themselves may change)"
                )
            raise ValueError("frozen Round-37 inputs or settings changed; evidence cannot be mixed")
        atomic_json(path, contract)
        atomic_json(EVIDENCE / "contract.json", contract)

    def selected_base(self) -> Path:
        if not (EVIDENCE / "codec.json").is_file():
            return R34
        report = json.loads((EVIDENCE / "codec.json").read_text())
        return Path(report["selected_artifact"]) if report.get("selected_artifact") else R34

    def keep(self, name: str) -> Path:
        if name == "x_gdn":
            return Path(str(XGDN) + ".keep_ids.json")
        if name == "week2_b":
            return Path(str(R13) + ".keep_ids.json")
        return Path(str(R34) + ".keep_ids.json")

    def artifact(self, name: str) -> Path:
        if name == "x_gdn":
            return XGDN
        if name == "week2_b":
            return R13
        return self.selected_base()

    def call_untracked(self, argv: list, log_name: str) -> None:
        log = self.logs / log_name
        child = self.launch(argv, log)
        while child.poll() is None:
            time.sleep(1)
        self.finish(child)
        if child.returncode:
            print("\n".join(log.read_text(errors="replace").splitlines()[-80:]), flush=True)
            raise RuntimeError(f"restore helper failed; see {log}")

    def restore_artifact(self, name: str, artifact: Path, keep: Path, out: Path) -> Path:
        marker = out / "r37_restore.json"
        contract = {"artifact": sha256(artifact), "keep": sha256(keep)}
        if marker.exists() and json.loads(marker.read_text()) == contract and list(out.glob("*.safetensors")):
            return out
        if out.exists():
            shutil.rmtree(out)
        self.call_untracked(
            [
                sys.executable,
                "scripts/15_restore_submission.py",
                "--model",
                SOURCE,
                "--artifact",
                artifact,
                "--embedding-fill",
                "token",
                "--out",
                out,
            ],
            f"restore-{name}.log",
        )
        atomic_json(marker, contract)
        return out

    def restore(self, name: str) -> Path:
        out = ROOT / "restores" / name
        if name in {"r34", "x_gdn"}:
            return self.restore_artifact(name, self.artifact(name), self.keep(name), out)
        if name == "week2_b":
            base = ROOT / "restores/week2_base"
            self.restore_artifact("week2-base", R13, self.keep(name), base)
            marker = out / "r37_adapter_restore.json"
            contract = {
                "base": sha256(R13),
                "adapter": sha256(R18_ADAPTER / "adapter_model.safetensors"),
            }
            if marker.exists() and json.loads(marker.read_text()) == contract and list(out.glob("*.safetensors")):
                return out
            if out.exists():
                shutil.rmtree(out)
            self.call_untracked(
                [
                    sys.executable,
                    "scripts/56_apply_adapter.py",
                    "--model",
                    base,
                    "--adapter",
                    R18_ADAPTER,
                    "--keep-ids",
                    self.keep(name),
                    "--out",
                    out,
                    "--strict-fp32-merge",
                ],
                "restore-week2-adapter.log",
            )
            atomic_json(marker, contract)
            shutil.rmtree(base, ignore_errors=True)
            return out
        if name in TRAINED:
            base = self.restore("r34")
            adapter = ROOT / "adapters" / name
            marker = out / "r37_adapter_restore.json"
            contract = {
                "base": sha256(self.selected_base()),
                "adapter": sha256(adapter / "adapter_model.safetensors"),
            }
            if marker.exists() and json.loads(marker.read_text()) == contract and list(out.glob("*.safetensors")):
                return out
            if out.exists():
                shutil.rmtree(out)
            self.call_untracked(
                [
                    sys.executable,
                    "scripts/56_apply_adapter.py",
                    "--model",
                    base,
                    "--adapter",
                    adapter,
                    "--keep-ids",
                    self.keep(name),
                    "--out",
                    out,
                    "--strict-fp32-merge",
                ],
                f"restore-{name}-adapter.log",
            )
            atomic_json(marker, contract)
            return out
        raise KeyError(name)

    def formal_valid(
        self, tag: str, snapshot: Path, count: int, policy: str, seed: int
    ) -> bool:
        try:
            SELECT.verify(EVIDENCE, tag, snapshot, count, policy, seed)
        except (SELECT.IncompleteEvidence, FileNotFoundError, json.JSONDecodeError, KeyError):
            return False
        return True

    def evaluate(
        self,
        name: str,
        suite: str,
        snapshot: Path,
        count: int,
        policy: str,
        seed: int,
    ) -> None:
        key = (
            f"{suite}-{name}-{policy}"
            if suite in {"gate", "main", "harddev"}
            else f"audit-{name}-{suite}"
        )
        tag = f"{name}_{suite}_{policy}"
        if self.formal_valid(tag, snapshot, count, policy, seed):
            self.mark(key)
            return
        self.reset(key)
        model = self.restore(name)
        settings = POLICIES[policy]
        argv = [
            "bash",
            "scripts/run_sharded.sh",
            self.args.gpus,
            "--model",
            model,
            "--backend",
            "vllm",
            "--datasets",
            "gate",
            "--examples-file",
            snapshot,
            "--limit",
            count,
            "--vocab-keep-file",
            self.keep(name),
            "--gpu-memory-utilization",
            ".92",
            "--max-new-tokens",
            MAX_NEW_TOKENS,
            "--enable-thinking",
            "--temperature",
            settings["temperature"],
            "--top-p",
            settings["top_p"],
            "--top-k",
            settings["top_k"],
            "--repetition-penalty",
            settings["repetition_penalty"],
            "--presence-penalty",
            settings["presence_penalty"],
            "--seed",
            seed,
            "--stop-token-id",
            STOP_TOKEN_IDS[0],
            "--stop-token-id",
            STOP_TOKEN_IDS[1],
            "--round",
            ROUND,
            "--run-name",
            tag,
        ]
        self.run_unmarked(key, argv)
        subprocess.run(
            [
                sys.executable,
                "scripts/03_merge_shards.py",
                "--experiments-dir",
                EVIDENCE,
                "--prefix",
                tag,
            ],
            check=True,
            env=self.env,
        )
        if not self.formal_valid(tag, snapshot, count, policy, seed):
            raise RuntimeError(f"merged evidence did not validate: {tag}")
        self.mark(key)

    def rollout(self, policy: str, seed: int) -> Path:
        key = f"rollout-{policy}"
        tag = f"r34_train_{policy}"
        output = EVIDENCE / tag / "generations.jsonl"
        snapshot = DATA / "rollout.jsonl"
        if self.formal_valid(tag, snapshot, 384, policy, seed):
            self.mark(key)
            return output
        self.reset(key)
        model = self.restore("r34")
        settings = POLICIES[policy]
        argv = [
            "bash",
            "scripts/run_sharded.sh",
            self.args.gpus,
            "--model",
            model,
            "--backend",
            "vllm",
            "--datasets",
            "gate",
            "--examples-file",
            snapshot,
            "--limit",
            "384",
            "--vocab-keep-file",
            self.keep("r34"),
            "--gpu-memory-utilization",
            ".92",
            "--max-new-tokens",
            MAX_NEW_TOKENS,
            "--enable-thinking",
            "--record-token-ids",
            "--temperature",
            settings["temperature"],
            "--top-p",
            settings["top_p"],
            "--top-k",
            settings["top_k"],
            "--repetition-penalty",
            settings["repetition_penalty"],
            "--presence-penalty",
            settings["presence_penalty"],
            "--seed",
            seed,
            "--stop-token-id",
            STOP_TOKEN_IDS[0],
            "--stop-token-id",
            STOP_TOKEN_IDS[1],
            "--round",
            ROUND,
            "--run-name",
            tag,
        ]
        self.run_unmarked(key, argv)
        subprocess.run(
            [sys.executable, "scripts/03_merge_shards.py", "--experiments-dir", EVIDENCE, "--prefix", tag],
            check=True,
            env=self.env,
        )
        if not self.formal_valid(tag, snapshot, 384, policy, seed):
            raise RuntimeError(f"merged rollout evidence did not validate: {tag}")
        self.mark(key)
        return output

    def write_control_physical(self, name: str) -> None:
        key = f"physical-{name}"
        if key in self.state["complete"]:
            return
        if name == "week2_b":
            files = [R13, self.keep(name), *sorted(path for path in R18_ADAPTER.rglob("*") if path.is_file())]
        else:
            files = [self.artifact(name), self.keep(name)]
        total = sum(path.stat().st_size for path in files)
        report = {
            "format": "eaimath-r37-control-physical-v1",
            "status": "READY" if total <= CEILING else "SIZE_REJECTED",
            "name": name,
            "files": {str(path): {"bytes": path.stat().st_size, "sha256": sha256(path)} for path in files},
            "total_bytes": total,
            "ceiling_bytes": CEILING,
            "margin_bytes": CEILING - total,
        }
        atomic_json(EVIDENCE / "physical" / f"{name}.json", report)
        self.mark(key, report["status"])

    def validate_adapter(self, name: str) -> None:
        key = f"physical-{name}"
        path = EVIDENCE / "physical" / f"{name}.json"
        argv = [
            sys.executable,
            "scripts/55_validate_adapter_representation.py",
            "--base-artifact",
            self.selected_base(),
            "--keep-ids",
            self.keep(name),
            "--adapter",
            ROOT / "adapters" / name,
            "--ceiling-bytes",
            CEILING,
            "--expected-rank",
            ARMS[name]["rank"],
            "--out",
            path,
        ]
        self.run(key, argv)
        report = json.loads(path.read_text())
        training = json.loads((ROOT / "adapters" / name / "training_report.json").read_text())
        report["status"] = "READY" if training["selected_step"] > 0 else "UNCHANGED_STEP_ZERO"
        if training["selected_step"] > 0 and training["merge_effect"]["changed_parameters"] == 0:
            report["status"] = "UNCHANGED_AFTER_BF16_MERGE"
        report["arm"] = name
        report["arm_config"] = ARMS[name]
        atomic_json(path, report)

    def cleanup_restore(self, name: str) -> None:
        path = ROOT / "restores" / name
        if path.is_dir():
            shutil.rmtree(path)

    def execute(self) -> None:
        if self.args.finalize_only:
            self.run("finalize", [sys.executable, "scripts/157_collect_round37.py"])
            print((self.logs / "finalize.log").read_text(), flush=True)
            return
        self.run("preflight", ["bash", "scripts/setup_round37.sh", "--check-only"])
        self.run(
            "snapshot",
            [sys.executable, "scripts/152_prepare_round37.py", "snapshot", "--traces", self.args.traces],
        )
        self.freeze()
        subprocess.run(
            [
                sys.executable,
                "scripts/12_round8_preflight.py",
                "--gpus",
                self.args.gpus,
                "--calibration",
                self.args.traces,
                "--min-free-disk-gb",
                "180",
                "--recommended-free-disk-gb",
                "260",
            ],
            check=True,
            env=self.env,
        )
        self.restore("r34")
        self.mark("restore-training-base")
        self.run("production-prefix-audit", [
            sys.executable, "scripts/154_cache_round37.py", "--audit-gold", DATA / "gold.jsonl",
            "--audit-models", SOURCE, ROOT / "restores/r34", "--audit-out", EVIDENCE / "prefix-preflight.json",
            "--device", "cuda:0"], self.gpus[0])
        ta = self.rollout("ta", 3701)
        qwen = self.rollout("qwen", 3702)
        self.run(
            "windows",
            [
                sys.executable,
                "scripts/152_prepare_round37.py",
                "windows",
                "--generations",
                ta,
                qwen,
            ],
        )
        self.run(
            "teacher-cache",
            [sys.executable, "scripts/154_cache_round37.py", "--device", "cuda:0"],
            self.gpus[0],
        )
        self.run_parallel_training()
        # Do not hold both GPUs idle on a lossless CPU codec before learning.
        # The codec remains exact and can only affect final physical charging.
        self.run("codec", [sys.executable, "scripts/153_codec_round37.py"])
        for name in CONTROLS:
            self.write_control_physical(name)
        for name in TRAINED:
            self.validate_adapter(name)
        ready = [
            name
            for name in ALL
            if json.loads((EVIDENCE / "physical" / f"{name}.json").read_text())["status"] == "READY"
        ]
        for name in ALL:
            if name not in ready:
                for policy in POLICIES:
                    self.mark(f"gate-{name}-{policy}", "not a changed physical candidate")
                self.mark(f"harddev-{name}-ta", "not a changed physical candidate")
                continue
            for policy in POLICIES:
                self.evaluate(name, "gate", Path("data/r27_reset/gate.jsonl"), 100, policy, 3704)
            self.evaluate(name, "harddev", DATA / "hard_dev100.jsonl", 100, "ta", 3708)
            self.cleanup_restore(name)
        self.run("screen", [sys.executable, "scripts/156_select_round37.py", "screen"])
        selected = json.loads((EVIDENCE / "screen.json").read_text())["selected"]
        main_names = list(CONTROLS) + selected
        for name in ALL:
            if name not in main_names:
                for policy in POLICIES:
                    self.mark(f"main-{name}-{policy}", "not top three")
                continue
            for policy in POLICIES:
                self.evaluate(name, "main", Path("data/r27_reset/checkpoint.jsonl"), 560, policy, 3705)
            self.cleanup_restore(name)
        self.run("nominate", [sys.executable, "scripts/156_select_round37.py", "nominate"])
        nominated = json.loads((EVIDENCE / "nomination.json").read_text())["selected"]
        hard_names = list(dict.fromkeys(["r34", "x_gdn", *nominated]))
        for name in ALL:
            if name not in hard_names:
                for suite, _, _, _ in AUDITS:
                    self.mark(f"audit-{name}-{suite}", "not nominee/control")
                continue
            for suite, snapshot, count, seed in AUDITS:
                self.evaluate(name, suite, snapshot, count, "ta", seed)
            self.cleanup_restore(name)
        self.run("finalize", [sys.executable, "scripts/157_collect_round37.py"])
        print((self.logs / "finalize.log").read_text(), flush=True)
        shutil.copyfile(self.logs / "finalize.log", EVIDENCE / "final-evidence.txt")
        if (ROOT / "restores").exists():
            shutil.rmtree(ROOT / "restores")
        self.mark("cleanup", "reproducible BF16 restores removed")
        atomic_json(STATE / "round.complete", {"status": "COMPLETE", "evidence": str(EVIDENCE / "archived-summary.json")})
        print("ROUND 37 COMPLETE; paste final-evidence.txt or the collector output", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpus", nargs="?", default="0")
    parser.add_argument("traces", nargs="?", type=Path, default=Path("data/traces.jsonl"))
    parser.add_argument("--finalize-only", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"\d+(,\d+)*", args.gpus):
        parser.error("unique comma-separated physical GPU IDs required")
    if len(set(args.gpus.split(","))) != len(args.gpus.split(",")):
        parser.error("GPU IDs must be unique")
    STATE.mkdir(parents=True, exist_ok=True)
    # Share the parent lock with revision 1 so both runners cannot accidentally
    # occupy the GPUs while reading incompatible revisions of the helper code.
    with (STATE.parent / "runner.lock").open("a+b") as parent_lock, (STATE / "runner.lock").open("w") as lock:
        try:
            fcntl.flock(parent_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("another Round-37 runner is active; stop it with Ctrl-C before starting revision 2")
        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGTERM, stop)
        Runner(args).execute()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(130) from exc
