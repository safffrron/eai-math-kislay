#!/usr/bin/env python3
"""Resumable Round-35 orchestration. No GPU allocation in the parent process."""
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

# This module imports torch only for CPU helpers. CUDA is never initialized in
# the orchestrator; every GPU worker has a fresh process and a single device.
from eaimath.frontier35 import (BASE, CEILING, CHALLENGERS, CONTROLS, EVIDENCE, R13,
                                RESIDUAL_ARMS, ROOT, ROUND, ROUNDING_ARMS, SOURCE,
                                atomic_json, sha256)

STATE = Path(".work/r35")
CHILDREN = set()


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, Path("scripts") / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stop(signum, _frame):
    for child in list(CHILDREN):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGTERM)
    deadline = time.monotonic() + 5
    while any(p.poll() is None for p in CHILDREN) and time.monotonic() < deadline:
        time.sleep(.1)
    for child in list(CHILDREN):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
    raise KeyboardInterrupt(f"stopped cleanly on signal {signum}; rerun the same command")


def discard(path: Path):
    # Only Round-35 explicitly named regenerable directories/files. Never
    # traverse symlinks, other rounds, data, experiments or checkpoint roots.
    if ".." in path.parts or any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError(f"unsafe cleanup target: {path}")
    bases = [ROOT.absolute() / n for n in ("restores", "artifacts", "fields", "fit-parts")]
    if not any(base in path.absolute().parents for base in bases):
        raise ValueError(f"not a named R35 intermediate: {path}")
    if path.is_dir():
        shutil.rmtree(path)
        print(f"removed reproducible intermediate: {path}", flush=True)
    elif path.exists():
        path.unlink()
        print(f"removed incomplete reproducible output: {path}", flush=True)


class Runner:
    def __init__(self, args):
        self.args = args
        self.gpus = args.gpus.split(",")
        self.log = EVIDENCE / "logs"
        self.log.mkdir(parents=True, exist_ok=True)
        STATE.mkdir(parents=True, exist_ok=True)
        self.progress = load_script("49_round_progress")
        self.collector = load_script("143_collect_round35")
        tasks = [("preflight", 5), ("snapshots", 10), ("restore-r34", 5), ("restore-r13", 5),
                 ("rollouts", 100), ("trajectories", 5), ("capture-teacher", 180), ("capture-student", 180)]
        tasks += [(f"build-{n}", 180 if n in ROUNDING_ARMS else 90 if n in RESIDUAL_ARMS else 10) for n in CHALLENGERS]
        tasks += [(f"{phase}-{n}", minutes) for n in CONTROLS+CHALLENGERS for phase, minutes in (("restore", 5), ("n100", 25), ("n560", 100))
                  if not (phase == "restore" and n in CONTROLS)]
        tasks += [("nominate", 1)]
        tasks += [(f"{phase}-{n}", minutes) for n in ("r34", "r13", "nominee") for phase, minutes in (("confirmation", 70), ("term65", 60))]
        tasks += [("finalize", 3)]
        manifest = {"version": "r35-v1", "round": "r35", "tasks": [
            {"key": k, "label": k.replace("-", " "), "expected_minutes": m} for k, m in tasks]}
        atomic_json(STATE / "manifest.json", manifest)
        self.state = self.progress.initialize(STATE / "progress.json", STATE / "manifest.json")
        self.env = dict(os.environ)
        self.env.pop("CUDA_VISIBLE_DEVICES", None)
        self.env.update(VLLM_ENABLE_V1_MULTIPROCESSING="0", EAIMATH_LOG_DIR=str(self.log),
                        PYTHONUNBUFFERED="1", OMP_NUM_THREADS="8", MKL_NUM_THREADS="8")
        # run_sharded.sh invokes `python`; make it the setup-tested interpreter.
        self.env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + self.env.get("PATH", "")

    def mark(self, key, action="complete", reason=""):
        self.progress.update(self.state, action, key, reason)
        self.progress.write(STATE / "progress.json", self.state)
        self.progress.display(self.state)

    def run_wave(self, jobs, tolerate=False, complete=True):
        """[(key, argv, physical_gpu_or_None)]; caller limits wave width."""
        workers = []
        for key, argv, gpu in jobs:
            self.mark(key, "start")
            env = dict(self.env)
            if gpu is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            file = self.log / f"{key}.log"
            handle = file.open("a")
            handle.write(f"\nR35 invocation {time.strftime('%Y-%m-%dT%H:%M:%S')}\n{argv!r}\n")
            handle.flush()
            process = subprocess.Popen([str(x) for x in argv], stdout=handle, stderr=subprocess.STDOUT,
                                       env=env, start_new_session=True)
            CHILDREN.add(process)
            workers.append((key, process, handle, file))
            print(f"  log: {file}", flush=True)
        last = time.monotonic()
        while any(p.poll() is None for _, p, _, _ in workers):
            time.sleep(1)
            if time.monotonic()-last >= 1800:
                self.progress.display(self.state)
                last = time.monotonic()
        failures = []
        for key, process, handle, file in workers:
            handle.close()
            CHILDREN.discard(process)
            if process.returncode:
                failures.append(key)
                print(f"FAILED {key} exit={process.returncode}; log={file}", flush=True)
                print("\n".join(file.read_text(errors="replace").splitlines()[-40:]), flush=True)
            elif complete:
                self.mark(key)
        if failures and not tolerate:
            raise RuntimeError(f"stopped at {failures}; completed outputs retained, rerun identical command")
        return failures

    def run(self, key, argv, gpu=None, complete=True):
        self.run_wave([(key, argv, gpu)], complete=complete)

    def freeze(self):
        if BASE.stat().st_size != 1_776_135_539:
            raise ValueError("R34 winner does not match the measured physical size")
        files = [BASE, Path(str(BASE)+".keep_ids.json"), R13, Path(str(R13)+".keep_ids.json"), self.args.traces,
                 *sorted(SOURCE.glob("*.safetensors")), *sorted(SOURCE.glob("*.json")),
                 *sorted(SOURCE.glob("*.jinja")), *sorted(SOURCE.glob("*.txt")),
                 *[Path("data/r27_reset") / f"{n}.jsonl" for n in ("gate", "checkpoint", "termination_dev")]]
        if not list(SOURCE.glob("*.safetensors")):
            raise ValueError("retained source safetensors missing")
        contract = {"version": "r35-v1", "files": {str(p): sha256(p) for p in files},
                    "ceiling": CEILING, "num_shards": len(self.gpus), "memory_utilization": .92,
                    "temperature": 0, "seed": 3401, "rp": 1.2, "stop_ids": [248044, 248046],
                    "max_tokens": 32768, "termination_tokens": 65536, "candidates": list(CHALLENGERS)}
        if contract["files"][str(R13)] != "2b63ba3af765f54baf78536c0b46b4a8ccf9f6ac2b294001b7653e9069410091":
            raise ValueError("retained R13 control hash differs from the published frontier")
        path = STATE / "contract.json"
        if path.exists() and json.loads(path.read_text()) != contract:
            raise ValueError("frozen R35 contract changed; GPU IDs may change, COUNT/files/settings may not")
        atomic_json(path, contract)
        atomic_json(EVIDENCE / "contract.json", contract)

    def artifact(self, name):
        return R13 if name == "r13" else BASE if name == "r34" or name in RESIDUAL_ARMS else ROOT / "artifacts" / f"{name}.ptz"

    def keep(self, name):
        return Path(str(self.artifact(name))+".keep_ids.json")

    def restore(self, name, key=None):
        key = key or f"restore-{name}"
        target = ROOT / "restores" / name
        marker = target / "r35_restore.json"
        contract = {"artifact_sha256": sha256(self.artifact(name)), "keep_sha256": sha256(self.keep(name)), "name": name}
        if name in RESIDUAL_ARMS:
            contract["adapter_sha256"] = sha256(ROOT / "adapters" / name / "adapter_model.safetensors")
            contract["adapter_config_sha256"] = sha256(ROOT / "adapters" / name / "adapter_config.json")
        if marker.exists() and json.loads(marker.read_text()) == contract and list(target.glob("*.safetensors")):
            self.mark(key)
            return
        if target.exists():
            discard(target)
        if name in RESIDUAL_ARMS:
            self.restore("r34")
            cmd = [sys.executable, "scripts/56_apply_adapter.py", "--model", ROOT / "restores/r34",
                   "--adapter", ROOT / "adapters" / name, "--keep-ids", self.keep(name), "--out", target,
                   "--device", "cuda:0", "--strict-fp32-merge"]
            self.run(key, cmd, self.gpus[0])
        else:
            self.run(key, [sys.executable, "scripts/15_restore_submission.py", "--model", SOURCE,
                           "--artifact", self.artifact(name), "--embedding-fill", "token", "--out", target])
        atomic_json(marker, contract)

    def evaluate(self, name, tier, snapshot, n, key=None, tokens=32768):
        key = key or f"{tier}-{name}"
        tag = f"{name}_{tier}"
        if (EVIDENCE / tag / "summary.json").exists() and (EVIDENCE / tag / "generations.jsonl").exists():
            try:
                self.collector.verify(EVIDENCE, name, tier, snapshot, n)
            except self.collector.IncompleteEvidence:
                print(f"[resume] partial merged evidence for {tag}; rerunning this suite", flush=True)
            else:
                self.mark(key)
                return
        self.restore(name)
        self.run(key, ["bash", "scripts/run_sharded.sh", self.args.gpus, "--model", ROOT / "restores" / name,
                       "--backend", "vllm", "--datasets", "gate", "--examples-file", snapshot,
                       "--limit", n, "--vocab-keep-file", self.keep(name), "--gpu-memory-utilization", ".92",
                       "--max-new-tokens", tokens, "--temperature", "0", "--repetition-penalty", "1.2",
                       "--seed", "3401", "--stop-token-id", "248044", "--stop-token-id", "248046",
                       "--round", ROUND, "--run-name", tag], complete=False)
        # Merge before marking the evidence reusable. Partial shards are never
        # accepted as a completed suite by verify().
        subprocess.run([sys.executable, "scripts/03_merge_shards.py", "--experiments-dir", str(EVIDENCE), "--prefix", tag], check=True, env=self.env)
        self.collector.verify(EVIDENCE, name, tier, snapshot, n)
        self.mark(key)

    def build(self):
        pending = []
        for name in CHALLENGERS:
            report_file = EVIDENCE / "physical" / f"{name}.json"
            if report_file.exists():
                report = json.loads(report_file.read_text())
                if report["status"] in {"READY", "SIZE_REJECTED"}:
                    file = ROOT / "adapters" / name / "adapter_model.safetensors" if name in RESIDUAL_ARMS else self.artifact(name)
                    expected = report.get("adapter_sha256") if name in RESIDUAL_ARMS else report["sha256"]
                    if sha256(file) != expected:
                        raise ValueError(f"completed physical candidate changed: {name}")
                    if sha256(self.keep(name)) != report["keep_sha256"]:
                        raise ValueError(f"candidate vocabulary changed: {name}")
                    if name in RESIDUAL_ARMS:
                        for relative, digest in report["adapter_files_sha256"].items():
                            if sha256(ROOT / "adapters" / name / relative) != digest:
                                raise ValueError(f"candidate adapter file changed: {name}/{relative}")
                    self.mark(f"build-{name}")
                    continue
                if report["status"] == "BUILD_ERROR" and not self.args.retry_failed:
                    self.mark(f"build-{name}", "skip", "previous build error; --retry-failed to retry")
                    continue
            if name in RESIDUAL_ARMS:
                command = [sys.executable, "scripts/142_fit_round35.py", name]
            else:
                artifact = self.artifact(name)
                for file in (artifact, Path(str(artifact)+".json"), self.keep(name)):
                    if file.exists():
                        discard(file)
                command = [sys.executable, "scripts/140_build_round35.py", name]
            pending.append((name, command))
        for offset in range(0, len(pending), len(self.gpus)):
            wave = pending[offset:offset+len(self.gpus)]
            failures = self.run_wave([(f"build-{n}", cmd, gpu) for (n, cmd), gpu in zip(wave, self.gpus)], tolerate=True)
            for key in failures:
                name = key.removeprefix("build-")
                atomic_json(EVIDENCE / "physical" / f"{name}.json", {"arm": name, "status": "BUILD_ERROR", "log": str(self.log / f"{key}.log")})
                self.mark(key, "skip", "build error explicitly retained; other independent arms continue")

    def execute(self):
        if self.args.finalize_only:
            self.collector.collect(EVIDENCE)
            self.mark("finalize")
            self.finish_retention()
            return
        if (STATE / "round.complete").exists():
            self.collector.collect(EVIDENCE)
            return
        self.run("preflight", ["bash", "scripts/setup_round35.sh", "--check-only"])
        self.freeze()
        # Hardware check is read-only and preserves the verified environment.
        subprocess.run([sys.executable, "scripts/12_round8_preflight.py", "--gpus", self.args.gpus,
                        "--calibration", str(self.args.traces), "--min-free-disk-gb", "160", "--recommended-free-disk-gb", "220"], check=True, env=self.env)
        self.run("snapshots", [sys.executable, "scripts/139_prepare_round35.py", "snapshots", "--traces", self.args.traces])
        self.restore("r34")
        self.restore("r13")
        for name in CONTROLS:
            charged = self.artifact(name).stat().st_size+self.keep(name).stat().st_size
            atomic_json(EVIDENCE / "physical" / f"{name}.json", {"status": "READY", "charged_bytes": charged,
                        "margin_bytes": CEILING-charged, "sha256": sha256(self.artifact(name))})
        self.evaluate("r34", "rollouts", Path("data/r35/rollout.jsonl"), 384, key="rollouts")
        self.run("trajectories", [sys.executable, "scripts/139_prepare_round35.py", "trajectories", "--generations", EVIDENCE / "r34_rollouts/generations.jsonl"])
        capture_jobs = [(f"capture-{role}", [sys.executable, "scripts/141_capture_round35.py", role], self.gpus[i % len(self.gpus)]) for i, role in enumerate(("teacher", "student"))]
        for offset in range(0, len(capture_jobs), len(self.gpus)):
            self.run_wave(capture_jobs[offset:offset+len(self.gpus)])
        self.build()
        for name in CONTROLS + CHALLENGERS:
            physical = json.loads((EVIDENCE / "physical" / f"{name}.json").read_text())
            if physical["status"] != "READY":
                for phase in ("restore", "n100", "n560"):
                    self.mark(f"{phase}-{name}", "skip", physical["status"])
                continue
            self.evaluate(name, "n100", Path("data/r27_reset/gate.jsonl"), 100)
            self.evaluate(name, "n560", Path("data/r27_reset/checkpoint.jsonl"), 560)
            if name not in CONTROLS:
                discard(ROOT / "restores" / name)
        self.run("nominate", [sys.executable, "scripts/143_collect_round35.py", "--nominate"])
        selected = json.loads((EVIDENCE / "live-nomination.json").read_text())["selected"]
        for label, name in [("r34", "r34"), ("r13", "r13")] + ([("nominee", selected[0])] if selected else []):
            self.evaluate(name, "confirmation", Path("data/r35/confirmation.jsonl"), 280, key=f"confirmation-{label}")
            self.evaluate(name, "term65", Path("data/r27_reset/termination_dev.jsonl"), 60, key=f"term65-{label}", tokens=65536)
        if not selected:
            for phase in ("confirmation", "term65"):
                self.mark(f"{phase}-nominee", "skip", "no valid challenger")
        self.run("finalize", [sys.executable, "scripts/143_collect_round35.py"])
        print((self.log / "finalize.log").read_text(), flush=True)
        self.finish_retention()

    def finish_retention(self):
        # Keep all compact physical candidates/factors until analysis. Only
        # remove dense BF16 restores; never delete old frontiers or evidence.
        for name in CONTROLS + CHALLENGERS:
            discard(ROOT / "restores" / name)
        self.progress.display(self.state)
        status = json.loads((EVIDENCE / "live-summary.json").read_text())["status"]
        atomic_json(STATE / "round.complete", {"status": status})
        print(f"ROUND 35 {status}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gpus", nargs="?", default="0")
    p.add_argument("traces", nargs="?", type=Path, default=Path("data/traces.jsonl"))
    p.add_argument("--finalize-only", action="store_true")
    p.add_argument("--retry-failed", action="store_true", help="retry failed BUILD arms; forbidden after nomination")
    a = p.parse_args()
    if not re.fullmatch(r"\d+(,\d+)*", a.gpus) or len(set(a.gpus.split(","))) != len(a.gpus.split(",")):
        p.error("physical GPU IDs must be unique comma-separated integers")
    if a.retry_failed and (EVIDENCE / "live-nomination.json").exists():
        p.error("cannot re-select after viewing confirmation; log failures and design a new round")
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / "runner.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("another Round-35 runner already owns the lock")
        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGTERM, stop)
        Runner(a).execute()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(130)
