"""Run the official size, visual-zero and sample-grading components on private copies.

Intentionally not eval.sh verification of published URLs. Run with the pinned
course evaluator interpreter. Pass a fresh run directory inside private scratch.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request

import yaml


def run(argv, **kwargs):
    return subprocess.run(list(map(str, argv)), check=True, **kwargs)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test(target, stage, course, run_dir, resume, utilization):
    import torch
    from importlib.metadata import version
    assert version("vllm") == "0.22.0+cu129" and torch.version.cuda == "12.9"
    root = run_dir/f"Compression_{target}"
    root.mkdir(parents=True, exist_ok=resume)
    bundle = stage/f"Compression_{target}"
    manifest = json.loads((bundle/"stage.json").read_text())
    # The official visual-zero operation is in-place. Never link the original.
    weights = root/"compressed"
    original = digest(bundle/"hf/model.safetensors")
    if original != manifest["sha256"]:
        raise ValueError("Staged package changed")
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               VLLM_USE_FLASHINFER_SAMPLER="0", TOKENIZERS_PARALLELISM="false")
    py = sys.executable
    restored = root/"restored"
    rp=root/"restore-receipt.json"
    if resume and rp.exists():
        receipt=json.loads(rp.read_text())
        if (receipt["input_sha256"] != original or receipt["target"] != target or
                not (restored/"config.json").is_file() or not any(restored.glob("*.safetensors"))):
            raise ValueError("Staged restore/receipt mismatch")
        if (root/"sample-receipt.json").is_file():
            print(f"Reusing completed {target}% sample receipt",flush=True); return
    else:
        shutil.copytree(bundle/"hf", weights)
        size = json.loads(run([py, course/"measure_checkpoint_bits.py", "--json", weights],
                              env=env, capture_output=True, text=True).stdout)
        frac = size["text_gb"]/8.0585
        print(f"{target}% official size fraction = {frac:.8f}", flush=True)
        if not 0 < frac <= target/100 or (target==20 and frac<=.1):
            raise ValueError("Wrong size classification")
        run([py, course/"ensure_visual_zero.py", weights], env=env)
        run([py, bundle/"Submission01/decompress.py", "--model_name", "Qwen-3.5-4B",
             "--checkpoint_path", weights, "--output_path", restored], cwd=bundle/"Submission01", env=env)
        receipt = dict(target=target, input_sha256=original, measured=size, size_frac=frac,
                       official_publication_verified=False, scope="local grader components; private staged bytes",
                       torch=torch.__version__, vllm=version("vllm"), max_output_tokens=32000)
        rp.write_text(json.dumps(receipt, indent=2))
    # Query the specific physical card using NVML, not by creating a CUDA context in
    # the launcher; the vLLM child must have that memory available throughout.
    gpu=os.environ["CUDA_VISIBLE_DEVICES"]
    if not gpu.isdecimal(): raise ValueError("The course vLLM version expects one numeric GPU index (not a UUID)")
    lines=subprocess.check_output(["nvidia-smi","-i",gpu,
        "--query-gpu=memory.free,memory.total","--format=csv,noheader,nounits"],text=True).strip().splitlines()
    if len(lines)!=1: raise ValueError("Select one physical GPU")
    free,total=map(int,lines[0].split(","))
    if free/total < utilization+.015:
        raise RuntimeError(f"Selected GPU has {free}/{total} MiB free; requested {utilization:.2f} plus headroom")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0)); port=sock.getsockname()[1]
    args=[py, "-m","vllm.entrypoints.openai.api_server","--model",str(restored),
          "--served-model-name","qwen-3.5-4b","--tensor-parallel-size","1",
          "--dtype","bfloat16","--max-model-len","33000","--language-model-only",
          "--host","127.0.0.1","--port",str(port),"--gpu-memory-utilization",str(utilization),"--max-num-seqs","32"]
    cfg=yaml.safe_load((course/"configs/eval_config.yaml").read_text())
    out=root/"sample.json"
    cfg.update(output=str(out), vllm_base_url=f"http://127.0.0.1:{port}/v1")
    config=root/"eval.yaml"; config.write_text(yaml.safe_dump(cfg))
    with (root/"vllm.log").open("w") as log:
        proc=subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            until=time.monotonic()+1800
            while time.monotonic()<until:
                if proc.poll() is not None: raise RuntimeError(f"vLLM exited; see {log.name}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health",timeout=2) as r:
                        if r.status==200: break
                except OSError: pass
                time.sleep(3)
            else: raise TimeoutError(f"vLLM startup; see {log.name}")
            run([py, course/"evaluation/run_eval.py","--config",config,"--dataset",
                 course/"datasets/CS6013_sample_math_format_dataset","--port",port,
                 "--limit","30","--max-new-tokens","32000","--max-concurrency","30"], cwd=course, env=env)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try: proc.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL); proc.wait()
    result=json.loads(out.read_text())
    summary=result["summary"]
    from datasets import load_from_disk
    expected=min(30,len(load_from_disk(str(course/"datasets/CS6013_sample_math_format_dataset"))["train"]))
    if expected <= 0 or summary["num_examples"] != expected:
        raise ValueError(f"Expected {expected} public samples, got {summary}")
    if len(result["predictions"])!=expected or not all(
            str(p.get("response") or "").strip() for p in result["predictions"]):
        raise ValueError("Public sample did not produce a nonempty response for every prompt")
    receipt.update(summary=summary, status="LOCAL_COMPONENTS_PASS", gpu_memory_utilization=utilization)
    (root/"sample-receipt.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt), flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("stage","course","run_dir"): p.add_argument(name, type=lambda s: Path(s).resolve())
    p.add_argument("--targets",type=int,choices=(10,20),nargs="+",default=[10,20])
    p.add_argument("--resume",action="store_true")
    p.add_argument("--gpu-memory-utilization",type=float,default=.90)
    a=p.parse_args(); failures=[]
    if not .35<=a.gpu_memory_utilization<=.95:p.error("Choose a fraction from 0.35 to 0.95")
    for t in a.targets:
        try: test(t,a.stage,a.course,a.run_dir,a.resume,a.gpu_memory_utilization)
        except Exception as e:
            import traceback
            traceback.print_exc(); failures.append(t)
    if failures: sys.exit(f"Failed private components: {failures}; no official URL verification")
