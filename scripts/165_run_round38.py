#!/usr/bin/env python3
"""R38 research runner: physical GPU workers, sparse progress, group-level A resume."""
import argparse
import contextlib
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from eaimath.frontier38 import *
from eaimath.frontier37 import POLICIES

CHILDREN = set()


def stop(signum, frame):
    for child in list(CHILDREN):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGTERM)
    raise KeyboardInterrupt("R38 stopped; rerun the same command to resume")


class Runner:
    def __init__(self, args):
        self.args = args
        self.gpus = args.gpus.split(",")
        if not all(x.isdigit() for x in self.gpus) or len(set(self.gpus)) != len(self.gpus):
            raise ValueError("GPU argument must be unique physical IDs, e.g. 2,3")
        self.state_path = Path(".work/r38/progress.json")
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {"done": {}, "started": time.time()}
        self.logs = EVIDENCE / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.env = dict(os.environ)
        self.env.pop("CUDA_VISIBLE_DEVICES", None)
        self.env.update(PYTHONUNBUFFERED="1", OMP_NUM_THREADS="8", MKL_NUM_THREADS="8", VLLM_ENABLE_V1_MULTIPROCESSING="0")
        self.tasks = ["setup", "data", "shared", "restore_x_gdn", "restore_r34", "student_rollouts", "repairs", "repair_assembly",
                      "learn_cold", "learn_direct", "learn_progressive", "learn_full_solution", "learn_prefix_repair"]
        for name in ("full_solution", "prefix_repair"):
            self.tasks += ["physical_"+name, "restore_"+name]
        self.a_names = ["cold", "direct_local", "progressive_local", "direct", "progressive", "progressive_bridge2"]
        for name in self.a_names:
            self.tasks += ["restore_a_"+name, "a_"+name+"_signal", "a_"+name+"_gate", "a_"+name+"_audit"]
        for name in ("r34", "x_gdn", "full_solution", "prefix_repair"):
            self.tasks += [f"{name}_dev", f"{name}_main_ta", f"{name}_main_qwen"]
        self.tasks += ["nominate"]
        for name in ("r34", "x_gdn", "full_solution", "prefix_repair"):
            self.tasks += [f"{name}_audit_s{seed}" for seed in (3810, 3820)]
        self.tasks += ["collect"]

    def mark(self, name, value="done"):
        self.state["done"][name] = value
        atomic_json(self.state_path, self.state)
        print(f"[R38 PROGRESS] {len(self.state['done'])}/{len(self.tasks)} stages | elapsed {(time.time()-self.state['started'])/3600:.1f}h | {name}: {value}", flush=True)

    def launch(self, name, argv, gpu=None):
        env = dict(self.env)
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        path = self.logs / (name+".log")
        handle = path.open("a")
        handle.write(f"\nR38 invocation {time.ctime()}: {argv}\n")
        handle.flush()
        print(f"[R38] {name}" + (f" on physical GPU {gpu}" if gpu is not None else "") + f"; {path}", flush=True)
        child = subprocess.Popen(list(map(str, argv)), stdout=handle, stderr=subprocess.STDOUT,
                                 env=env, start_new_session=True)
        child.r38_handle = handle
        child.r38_log = path
        CHILDREN.add(child)
        return child

    def wait(self, active, on_success=None):
        last = time.monotonic()
        failed = []
        while active:
            for name, child in list(active.items()):
                if child.poll() is None:
                    continue
                child.r38_handle.close()
                CHILDREN.discard(child)
                if child.returncode:
                    failed.append((name, child.r38_log))
                    print(f"[R38 FAILED] {name} exited {child.returncode}; log: {child.r38_log}\n"
                          + "\n".join(child.r38_log.read_text(errors="replace").splitlines()[-35:]), flush=True)
                    if len(active) > 1:
                        print("[R38] Independent workers will finish; this batch has failed and later stages will not start.", flush=True)
                elif on_success is not None:
                    on_success(name)
                del active[name]
            if active:
                time.sleep(2)
                if time.monotonic()-last >= 1800:
                    print("[R38 heartbeat] active: " + ", ".join(active), flush=True)
                    if failed:
                        print("[R38 FAILED workers] " + ", ".join(name for name, _ in failed), flush=True)
                    for arm in ("direct", "progressive"):
                        path = ROOT / "learning" / arm / "progress.json"
                        if "learn_"+arm in active and path.exists():
                            status = json.loads(path.read_text())
                            print(f"  A {arm}: {len(status['groups'])}/24 hybrid groups completed", flush=True)
                    last = time.monotonic()
        if failed:
            raise RuntimeError("R38 workers failed: " + ", ".join(name for name, _ in failed)
                               + "; successful files retained; rerun the same command")

    def run(self, name, argv, gpu=None):
        if name in self.state["done"]:
            return
        self.wait({name: self.launch(name, argv, gpu)})
        self.mark(name)

    def parallel(self, jobs):
        jobs = [job for job in jobs if job[0] not in self.state["done"]]
        for offset in range(0, len(jobs), len(self.gpus)):
            batch = jobs[offset:offset+len(self.gpus)]
            self.wait({name: self.launch(name, argv, gpu) for (name, argv), gpu in zip(batch, self.gpus)},
                      on_success=self.mark)

    def eval(self, key, model, keep, data, seed=3808, policy="ta"):
        if key in self.state["done"]:
            return
        active = {}
        expected = {r["example_id"] for r in read_rows(data)}
        for shard, gpu in enumerate(self.gpus):
            tag = key + (f"_shard{shard}of{len(self.gpus)}" if len(self.gpus)>1 else "")
            summary = EVIDENCE / tag / "summary.json"
            generations = EVIDENCE / tag / "generations.jsonl"
            wanted = {r["example_id"] for r in read_rows(data)[shard::len(self.gpus)]}
            if summary.exists() and generations.exists() and {r["example_id"] for r in read_rows(generations)} == wanted:
                continue
            argv = [sys.executable, "scripts/02_baseline_eval.py", "--model", model, "--examples-file", data,
                    "--run-name", key, "--output-dir", EVIDENCE, "--backend", "vllm", "--max-new-tokens", 32768,
                    "--gpu-memory-utilization", .92, "--seed", seed, "--enable-thinking", "--vocab-keep-file", keep,
                    "--num-shards", len(self.gpus), "--shard-index", shard, "--record-token-ids",
                    "--stop-token-id", 248044, "--stop-token-id", 248046]
            for knob, value in POLICIES[policy].items():
                argv += ["--"+knob.replace("_", "-"), value]
            active[tag] = self.launch(tag, argv, gpu)
        self.wait(active)
        self.wait({"merge": self.launch("merge_"+key, [sys.executable, "scripts/03_merge_shards.py", "--prefix", key,
                                                     "--experiments-dir", EVIDENCE])})
        rows = read_rows(EVIDENCE / key / "generations.jsonl")
        if len(rows) != len(expected) or {r["example_id"] for r in rows} != expected:
            raise RuntimeError(f"incomplete evaluation {key}")
        self.mark(key)

    def accuracy(self, key):
        path = EVIDENCE / key / "generations.jsonl"
        rows = read_rows(path) if path.exists() else []
        return sum(bool(r["correct"]) for r in rows)/len(rows) if rows else 0.

    def restore_base(self, name, artifact):
        out = ROOT / "restores" / name
        if "restore_"+name in self.state["done"]:
            return
        if out.exists():
            # Only an R38 derived restore is discarded after an interrupted write.
            assert out.parent == ROOT / "restores"
            shutil.rmtree(out)
        self.run("restore_"+name, [sys.executable, "scripts/15_restore_submission.py", "--model", SOURCE,
                 "--artifact", artifact, "--out", out, "--embedding-fill", "token"])

    def execute(self):
        py = sys.executable
        self.run("setup", ["bash", "scripts/setup_round38.sh"])
        self.run("data", [py, "scripts/161_prepare_round38.py", "--traces", self.args.traces])
        contract_path = EVIDENCE / "contract.json"
        from eaimath.frontier36 import resolve_safetensor_files
        contract = {"gpus_count": len(self.gpus), "manifest": sha(DATA / "manifest.json"),
                    "x_gdn": sha(XGDN), "r34": sha(R34), "r13": sha(R13),
                    "evaluation_inputs": {str(p): sha(p) for p in (Path("data/r27_reset/gate.jsonl"),
                        Path("data/r27_reset/checkpoint.jsonl"), Path(str(XGDN)+".keep_ids.json"),
                        Path(str(R34)+".keep_ids.json"), SOURCE / "config.json")},
                    "source": {str(p): sha(p) for p in resolve_safetensor_files(SOURCE)},
                    "protocol": 1, "a_steps": 512, "a_length": 1536}
        if contract_path.exists():
            assert json.loads(contract_path.read_text()) == contract, "R38 input contract changed"
        else:
            atomic_json(contract_path, contract)
        if "shared" not in self.state["done"] and (ROOT / "shared.pt").exists():
            (ROOT / "shared.pt").unlink()  # incomplete, reproducible extraction only
        self.run("shared", [py, "scripts/87_prepare_round26_shared.py", "--artifact", R13, "--out", ROOT / "shared.pt"])
        self.restore_base("x_gdn", XGDN)
        self.restore_base("r34", R34)
        # A is first: no more spending days solely on Bucket-B side branches.
        self.run("learn_cold", [py, "scripts/162_learn_round38_a.py", "cold"], self.gpus[0])
        self.parallel([(f"learn_{arm}", [py, "scripts/162_learn_round38_a.py", arm]) for arm in ("direct", "progressive")])
        self.eval("student_rollouts", ROOT / "restores/x_gdn", Path(str(XGDN)+".keep_ids.json"), DATA / "b_train1024.jsonl", 3805)
        if "repairs" not in self.state["done"]:
            self.wait({f"repairs_{i}": self.launch(f"repairs_{i}", [py, "scripts/163_repair_round38.py", "generate",
                "--rollouts", EVIDENCE / "student_rollouts/generations.jsonl", "--shard", i, "--shards", len(self.gpus)], gpu)
                for i, gpu in enumerate(self.gpus)})
            self.mark("repairs")
        self.run("repair_assembly", [py, "scripts/163_repair_round38.py", "assemble", "--rollouts", EVIDENCE / "student_rollouts/generations.jsonl"])
        adequate = json.loads((EVIDENCE / "repair-yield.json").read_text())["adequate"]
        if adequate:
            self.parallel([(f"learn_{arm}", [py, "scripts/164_train_round38_b.py", arm]) for arm in ("full_solution", "prefix_repair")])
        else:
            for arm in ("full_solution", "prefix_repair"):
                self.mark("learn_"+arm, "underpowered: no training")
        for arm in ("full_solution", "prefix_repair"):
            if not adequate:
                self.mark("physical_"+arm, "not trained")
                self.mark("restore_"+arm, "not trained")
                continue
            self.run("physical_"+arm, [py, "scripts/55_validate_adapter_representation.py", "--base-artifact", XGDN,
                "--keep-ids", Path(str(XGDN)+".keep_ids.json"), "--adapter", ROOT / "adapters" / arm,
                "--ceiling-bytes", B_CEILING, "--expected-rank", 8, "--out", EVIDENCE / f"physical_{arm}.json"])
            out = ROOT / "restores" / arm
            if "restore_"+arm not in self.state["done"] and out.exists():
                shutil.rmtree(out)
            self.run("restore_"+arm, [py, "scripts/56_apply_adapter.py", "--model", ROOT / "restores/x_gdn",
                "--adapter", ROOT / "adapters" / arm, "--keep-ids", Path(str(XGDN)+".keep_ids.json"), "--out", out,
                "--strict-fp32-merge"])
        signal_file = DATA / "signal24.jsonl"
        write_rows(signal_file, read_rows("data/r27_reset/gate.jsonl")[:24])
        for arm in self.a_names:
            artifact = ROOT / "artifacts" / f"a_{arm}.pt"
            out = ROOT / "restores" / f"a_{arm}"
            # The explicitly labelled 2-bit bridge is a control, not an A claim.
            if artifact.stat().st_size > A_CEILING and "bridge" not in arm:
                for key in ("restore_a_"+arm, "a_"+arm+"_signal", "a_"+arm+"_gate", "a_"+arm+"_audit"):
                    self.mark(key, "physical size rejected")
                continue
            if "restore_a_"+arm not in self.state["done"] and out.exists():
                shutil.rmtree(out)
            self.run("restore_a_"+arm, [py, "scripts/162_learn_round38_a.py", "restore", "--artifact", artifact, "--out", out])
            key = "a_"+arm
            self.eval(key+"_signal", out, out / "keep_ids.json", signal_file)
            if self.accuracy(key+"_signal") >= 2/24:
                self.eval(key+"_gate", out, out / "keep_ids.json", Path("data/r27_reset/gate.jsonl"))
            else:
                self.mark(key+"_gate", "signal below 2/24")
            if self.accuracy(key+"_gate") >= .10 and "bridge" not in arm:
                self.eval(key+"_audit", out, out / "keep_ids.json", DATA / "omni_audit300.jsonl", 3810)
            else:
                self.mark(key+"_audit", "no competent final-A promotion")
        controls = ["r34", "x_gdn"]
        arms = ["full_solution", "prefix_repair"] if adequate else []
        for name in controls + ["full_solution", "prefix_repair"]:
            if name not in controls+arms:
                for suffix in ("dev", "main_ta", "main_qwen"):
                    self.mark(name+"_"+suffix, "not trained")
                continue
            base = R34 if name == "r34" else XGDN
            out = ROOT / "restores" / name
            keep = Path(str(base)+".keep_ids.json")
            self.eval(name+"_dev", out, keep, DATA / "omni_dev100.jsonl")
            for policy in ("ta", "qwen"):
                self.eval(name+"_main_"+policy, out, keep, Path("data/r27_reset/checkpoint.jsonl"), 3808, policy)
        eligible = [n for n in arms if self.accuracy(n+"_dev") >= self.accuracy("x_gdn_dev")+.02-1e-9
                    and self.accuracy(n+"_main_ta") >= self.accuracy("x_gdn_main_ta")-2/560-1e-9
                    and self.accuracy(n+"_main_qwen") >= self.accuracy("x_gdn_main_qwen")-3/560-1e-9]
        winner = max(eligible, key=lambda n: self.accuracy(n+"_dev")) if eligible else None
        nomination = {"winner": winner, "rule": "dev +2 answers; main neutral no worse than -2, Qwen no worse than -3; sealed audit unseen"}
        if "nominate" not in self.state["done"]:
            atomic_json(EVIDENCE / "nomination.json", nomination)
            self.mark("nominate")
        else:
            assert json.loads((EVIDENCE / "nomination.json").read_text()) == nomination
        for name in controls+["full_solution", "prefix_repair"]:
            for seed in (3810, 3820):
                key = f"{name}_audit_s{seed}"
                if name not in controls and name != winner:
                    self.mark(key, "not nominated before audit")
                else:
                    base = R34 if name == "r34" else XGDN
                    self.eval(key, ROOT / "restores" / name, Path(str(base)+".keep_ids.json"), DATA / "omni_audit300.jsonl", seed)
        # Mark before collection so the final printed total includes itself.
        self.mark("collect")
        self.wait({"collect": self.launch("collect", [py, "scripts/166_collect_round38.py"])})
        print((EVIDENCE / "final-evidence.txt").read_text())
        print("ROUND 38 COMPLETE. No submission or narrative checkpoint created.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("gpus")
    parser.add_argument("traces", type=Path, nargs="?", default=Path("data/traces.jsonl"))
    args = parser.parse_args()
    lock = Path(".work/r38/runner.lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGTERM, stop)
        Runner(args).execute()


if __name__ == "__main__":
    main()
