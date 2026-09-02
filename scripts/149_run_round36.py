#!/usr/bin/env python3
"""Crash-resumable Round-36 orchestrator; parent never initializes CUDA."""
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

from eaimath.frontier36 import (ALL, AR200, CHALLENGERS, CONTROLS, EVIDENCE,
                                POLICIES, R34, ROOT, ROUND, SOURCE, atomic_json, sha256)

STATE=Path(".work/r36"); CHILDREN=set()


def module(name):
    spec=importlib.util.spec_from_file_location(name, Path("scripts")/f"{name}.py")
    value=importlib.util.module_from_spec(spec); spec.loader.exec_module(value); return value


def stop(signum, _frame):
    for child in list(CHILDREN):
        with contextlib.suppress(ProcessLookupError): os.killpg(child.pid, signal.SIGTERM)
    deadline=time.monotonic()+8
    while any(child.poll() is None for child in CHILDREN) and time.monotonic()<deadline:
        time.sleep(.1)
    for child in list(CHILDREN):
        if child.poll() is None:
            with contextlib.suppress(ProcessLookupError): os.killpg(child.pid, signal.SIGKILL)
    raise KeyboardInterrupt(f"Round 36 stopped cleanly on signal {signum}; rerun the identical command")


class Runner:
    def __init__(self, args):
        self.a=args; self.gpus=args.gpus.split(","); self.collector=module("148_collect_round36")
        self.logs=EVIDENCE/"logs"; self.logs.mkdir(parents=True, exist_ok=True); STATE.mkdir(parents=True, exist_ok=True)
        self.state_file=STATE/"progress.json"
        self.tasks=["preflight"]+[f"build-{n}" for n in CHALLENGERS]+["proxy"]
        self.tasks += [f"gate-{n}-{p}" for n in ALL for p in POLICIES]+["screen"]
        self.tasks += [f"main-{n}-{p}" for n in ALL for p in POLICIES]+["nominate","benchmarks"]
        self.tasks += [f"audit-{n}-{s}" for n in ALL for s in ("rimo335_s1","contest63_s2")]+["finalize"]
        self.state=json.loads(self.state_file.read_text()) if self.state_file.exists() else {"complete":{},"started":time.time()}
        self.env=dict(os.environ); self.env.pop("CUDA_VISIBLE_DEVICES",None)
        self.env.update(VLLM_ENABLE_V1_MULTIPROCESSING="0", EAIMATH_LOG_DIR=str(self.logs),
                        PYTHONUNBUFFERED="1", OMP_NUM_THREADS="8", MKL_NUM_THREADS="8")
        self.env["PATH"]=str(Path(sys.executable).parent)+os.pathsep+self.env.get("PATH","")

    def mark(self,key,status="done"):
        self.state["complete"][key]=status; atomic_json(self.state_file,self.state)
        done=len(self.state["complete"]); total=len(self.tasks); elapsed=(time.time()-self.state["started"])/3600
        print(f"[R36 PROGRESS] {100*done/total:5.1f}% | {done}/{total} stages | elapsed {elapsed:.1f}h | {key}: {status}",flush=True)

    def run(self,key,argv,gpu=None):
        if key in self.state["complete"]: return
        env=dict(self.env)
        if gpu is not None: env["CUDA_VISIBLE_DEVICES"]=str(gpu)
        log=self.logs/f"{key}.log"; handle=log.open("a")
        handle.write(f"\nR36 invocation {time.strftime('%Y-%m-%dT%H:%M:%S')}\n{[str(x) for x in argv]!r}\n"); handle.flush()
        print(f"[R36] active: {key}; log={log}",flush=True)
        child=subprocess.Popen([str(x) for x in argv],stdout=handle,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        CHILDREN.add(child); last=time.monotonic()
        while child.poll() is None:
            time.sleep(1)
            if time.monotonic()-last >= 1800:
                print(f"[R36 heartbeat] {key} still active; see {log}",flush=True); last=time.monotonic()
        CHILDREN.discard(child); handle.close()
        if child.returncode:
            print("\n".join(log.read_text(errors="replace").splitlines()[-60:]),flush=True)
            raise RuntimeError(f"{key} failed with exit {child.returncode}; outputs retained; rerun identical command")
        self.mark(key)

    def artifact(self,name):
        return R34 if name=="r34" else AR200 if name=="ar_200" else ROOT/"artifacts"/f"{name}.ptz"

    def keep(self,name): return Path(str(self.artifact(name))+".keep_ids.json")

    def physical(self,name): return json.loads((EVIDENCE/"physical"/f"{name}.json").read_text())

    def restore(self,name):
        out=ROOT/"restores"/name; marker=out/"r36_restore.json"
        contract={"artifact":sha256(self.artifact(name)),"keep":sha256(self.keep(name))}
        if marker.exists() and json.loads(marker.read_text())==contract and list(out.glob("*.safetensors")): return out
        if out.exists(): shutil.rmtree(out)
        command=[sys.executable,"scripts/15_restore_submission.py","--model",SOURCE,"--artifact",self.artifact(name),
                 "--embedding-fill","token","--out",out]
        subprocess.run([str(x) for x in command],check=True,env=self.env)
        atomic_json(marker,contract); return out

    def evaluate(self,name,suite,snapshot,count,policy,seed):
        key=f"{suite}-{name}-{policy}" if suite in {"gate","main"} else f"audit-{name}-{suite}"
        tag=f"{name}_{suite}_{policy}" if suite in {"gate","main"} else f"{name}_{suite}"
        if (EVIDENCE/tag/"summary.json").exists():
            try: self.collector.verify(EVIDENCE,tag,snapshot,count,policy,seed)
            except self.collector.IncompleteEvidence: pass
            else: self.mark(key); return
        model=self.restore(name); p=POLICIES[policy]
        argv=["bash","scripts/run_sharded.sh",self.a.gpus,"--model",model,"--backend","vllm","--datasets","gate",
              "--examples-file",snapshot,"--limit",count,"--vocab-keep-file",self.keep(name),
              "--gpu-memory-utilization",".92","--max-new-tokens","32768","--temperature",p["temperature"],
              "--top-p",p["top_p"],"--top-k",p["top_k"],"--repetition-penalty",p["repetition_penalty"],
              "--presence-penalty",p["presence_penalty"],"--seed",seed,"--stop-token-id","248044",
              "--stop-token-id","248046","--round",ROUND,"--run-name",tag]
        self.run(key,argv)
        subprocess.run([sys.executable,"scripts/03_merge_shards.py","--experiments-dir",str(EVIDENCE),"--prefix",tag],check=True,env=self.env)
        self.collector.verify(EVIDENCE,tag,snapshot,count,policy,seed)

    def freeze(self):
        files=[R34,Path(str(R34)+".keep_ids.json"),AR200,Path(str(AR200)+".keep_ids.json"),
               Path("checkpoints/r35/fields/teacher/complete.json"),Path("checkpoints/r35/fields/teacher/metadata.json"),
               Path("data/r27_reset/gate.jsonl"),Path("data/r27_reset/checkpoint.jsonl"),self.a.traces]
        contract={"format":"eaimath-r36-contract-v1","files":{str(p):sha256(p) for p in files},
                  "gpus":len(self.gpus),"ceiling":1_863_965_619,"max_tokens":32768,"policies":POLICIES}
        path=STATE/"contract.json"
        if path.exists() and json.loads(path.read_text()) != contract:
            previous = json.loads(path.read_text())
            if previous.get("gpus") != contract["gpus"]:
                raise ValueError(
                    f"Round 36 was frozen for {previous.get('gpus')} GPUs, but this command supplied "
                    f"{contract['gpus']}; GPU IDs may change, but resume with the same GPU count"
                )
            raise ValueError("frozen R36 inputs/settings changed; completed evidence cannot be mixed")
        atomic_json(path,contract); atomic_json(EVIDENCE/"contract.json",contract)

    def execute(self):
        if self.a.finalize_only:
            self.collector.collect(EVIDENCE); self.mark("finalize"); return
        self.run("preflight",["bash","scripts/setup_round36.sh","--check-only"]); self.freeze()
        subprocess.run([sys.executable,"scripts/12_round8_preflight.py","--gpus",self.a.gpus,"--calibration",self.a.traces,
                        "--min-free-disk-gb","140","--recommended-free-disk-gb","220"],check=True,env=self.env)
        for name,artifact in (("r34",R34),("ar_200",AR200)):
            charged=artifact.stat().st_size+Path(str(artifact)+".keep_ids.json").stat().st_size
            atomic_json(EVIDENCE/"physical"/f"{name}.json",{"status":"READY","charged_bytes":charged,
                        "margin_bytes":1_863_965_619-charged,"sha256":sha256(artifact)})
        for name in CHALLENGERS[:5]: self.run(f"build-{name}",[sys.executable,"scripts/146_build_round36.py",name])
        self.run("proxy",[sys.executable,"scripts/146_build_round36.py","proxy","--device","cuda:0"],self.gpus[0])
        for name in CHALLENGERS[5:]: self.run(f"build-{name}",[sys.executable,"scripts/146_build_round36.py",name])
        ready=[n for n in ALL if self.physical(n)["status"]=="READY"]
        for name in ALL:
            if name not in ready:
                for policy in POLICIES: self.mark(f"gate-{name}-{policy}",self.physical(name)["status"])
                continue
            for policy in POLICIES: self.evaluate(name,"gate",Path("data/r27_reset/gate.jsonl"),100,policy,3601)
        self.run("screen",[sys.executable,"scripts/148_collect_round36.py","screen"])
        selected=json.loads((EVIDENCE/"screen.json").read_text())["selected"]; full=list(CONTROLS)+selected
        for name in ALL:
            if name not in full:
                for policy in POLICIES: self.mark(f"main-{name}-{policy}","not top4")
                continue
            for policy in POLICIES: self.evaluate(name,"main",Path("data/r27_reset/checkpoint.jsonl"),560,policy,3601)
        self.run("nominate",[sys.executable,"scripts/148_collect_round36.py","nominate"])
        nominee=json.loads((EVIDENCE/"nomination.json").read_text())["selected"]
        self.run("benchmarks",[sys.executable,"scripts/147_prepare_round36.py"])
        finals=list(CONTROLS)+nominee
        for name in ALL:
            if name not in finals:
                for suite in ("rimo335_s1","contest63_s2"): self.mark(f"audit-{name}-{suite}","not nominee/control")
                continue
            self.evaluate(name,"rimo335_s1",Path("data/r36/rimo335.jsonl"),335,"ta",3602)
            self.evaluate(name,"contest63_s2",Path("data/r36/contest63.jsonl"),63,"ta",3603)
        self.run("finalize",[sys.executable,"scripts/148_collect_round36.py","collect"])
        print((self.logs/"finalize.log").read_text(),flush=True)
        for path in (ROOT/"restores").glob("*"):
            if path.is_dir(): shutil.rmtree(path)
        atomic_json(STATE/"round.complete",{"status":"COMPLETE"})


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("gpus",nargs="?",default="0"); p.add_argument("traces",nargs="?",type=Path,default=Path("data/traces.jsonl")); p.add_argument("--finalize-only",action="store_true"); a=p.parse_args()
    if not re.fullmatch(r"\d+(,\d+)*",a.gpus) or len(set(a.gpus.split(",")))!=len(a.gpus.split(",")): p.error("unique comma-separated physical GPU IDs required")
    STATE.mkdir(parents=True,exist_ok=True)
    with (STATE/"runner.lock").open("w") as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise SystemExit("another Round-36 runner owns the lock")
        signal.signal(signal.SIGINT,stop); signal.signal(signal.SIGTERM,stop)
        Runner(a).execute()


if __name__=="__main__":
    try: main()
    except KeyboardInterrupt as exc: print(str(exc),file=sys.stderr); raise SystemExit(130)
