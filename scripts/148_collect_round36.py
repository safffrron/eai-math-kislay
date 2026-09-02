#!/usr/bin/env python3
"""Validate, select and report Round-36 physical/stochastic evidence."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from eaimath.frontier36 import (ALL, CHALLENGERS, CONTROLS, EVIDENCE, POLICIES,
                                atomic_json, sha256)


class IncompleteEvidence(RuntimeError): pass


def raw(root: Path, tag: str):
    path = root / tag / "generations.jsonl"
    if not path.exists(): return None
    values = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    lookup = {str(r["example_id"]): r for r in values}
    if len(lookup) != len(values): raise ValueError(f"duplicate IDs: {tag}")
    return lookup


def verify(root: Path, tag: str, snapshot: Path, count: int, policy: str, seed: int):
    values = raw(root, tag)
    if values is None or len(values) != count: raise IncompleteEvidence(tag)
    expected = {str(json.loads(line)["example_id"]) for line in snapshot.read_text().splitlines() if line.strip()}
    if len(expected) != count or set(values) != expected:
        raise ValueError(f"wrong example IDs: {tag}")
    summary = json.loads((root / tag / "summary.json").read_text())
    config = summary["config"]; wanted = POLICIES[policy]
    checks = {"backend": "vllm", "max_new_tokens": 32768, "seed": seed,
              "temperature": wanted["temperature"], "top_p": wanted["top_p"],
              "top_k": wanted["top_k"], "repetition_penalty": wanted["repetition_penalty"],
              "presence_penalty": wanted["presence_penalty"],
              "stop_token_ids": [248044, 248046], "examples_sha256": sha256(snapshot)}
    if any(config.get(k) != v for k, v in checks.items()):
        raise ValueError(f"generation contract mismatch {tag}: " +
                         str({k: (config.get(k), v) for k, v in checks.items() if config.get(k) != v}))
    actual = sum(bool(r["correct"]) for r in values.values()) / count
    if abs(actual-float(summary["overall"]["accuracy"])) > 1e-9:
        raise ValueError(f"raw/summary accuracy mismatch: {tag}")
    return summary["overall"]


def paired(left, right):
    if set(left) != set(right): raise ValueError("paired sets differ")
    gain = [k for k in left if right[k]["correct"] and not left[k]["correct"]]
    loss = [k for k in left if left[k]["correct"] and not right[k]["correct"]]
    n = len(gain)+len(loss)
    p = 1. if not n else min(1., 2*sum(math.comb(n, k) for k in range(min(len(gain), len(loss))+1))/2**n)
    return {"gained": gain, "lost": loss, "net": len(gain)-len(loss), "exact_mcnemar_p": p}


def physical_ready(root, name):
    return json.loads((root / "physical" / f"{name}.json").read_text()).get("status") == "READY"


def screen(root=EVIDENCE):
    available = [n for n in ALL if physical_ready(root, n)]
    scores = {}
    for name in available:
        values = {policy: verify(root, f"{name}_gate_{policy}", Path("data/r27_reset/gate.jsonl"), 100, policy, 3601)["accuracy"]
                  for policy in POLICIES}
        scores[name] = values
    # Optimize the disclosed T=1 policy, use the Qwen policy as robustness and
    # deterministic as a safety tie-break. Controls do not consume top-4 slots.
    ranking = sorted(CHALLENGERS, key=lambda n: (
                     -(scores.get(n, {}).get("ta", -1)+scores.get(n, {}).get("qwen", -1)),
                     -scores.get(n, {}).get("ta", -1), -scores.get(n, {}).get("det", -1), n))
    selected = [n for n in ranking if n in scores][:4]
    report = {"selected": selected, "ranking": ranking, "scores": scores,
              "rule": "top4 challengers by mean of two T=1 n100 policies; neutral then deterministic tie-break",
              "caveat": "T=1 and 32k are TA-confirmed; undisclosed sampling knobs use an explicit neutral proxy."}
    frozen = root / "screen.json"
    if frozen.exists() and json.loads(frozen.read_text()) != report:
        raise ValueError("screen changed after downstream evidence")
    atomic_json(frozen, report); print(json.dumps(report, indent=2)); return report


def nominate(root=EVIDENCE):
    screen_report = json.loads((root / "screen.json").read_text())
    names = list(CONTROLS) + screen_report["selected"]
    r34_det = verify(root, "r34_main_det", Path("data/r27_reset/checkpoint.jsonl"), 560, "det", 3601)["accuracy"]
    scores = {}
    for name in names:
        det = verify(root, f"{name}_main_det", Path("data/r27_reset/checkpoint.jsonl"), 560, "det", 3601)["accuracy"]
        ta = verify(root, f"{name}_main_ta", Path("data/r27_reset/checkpoint.jsonl"), 560, "ta", 3601)["accuracy"]
        qwen = verify(root, f"{name}_main_qwen", Path("data/r27_reset/checkpoint.jsonl"), 560, "qwen", 3601)["accuracy"]
        scores[name] = {"det": det, "ta": ta, "qwen": qwen,
                        "combined": .2*det+.4*ta+.4*qwen,
                        "det_safety": det >= r34_det-.01}
    candidates = [n for n in screen_report["selected"] if scores[n]["det_safety"]]
    ranking = sorted(candidates, key=lambda n: (-scores[n]["combined"], -scores[n]["ta"], -scores[n]["det"], n))
    report = {"selected": ranking[:1], "ranking": ranking, "scores": scores,
              "rule": "40% neutral-T1 + 40% Qwen-T1 + 20% deterministic, with <=1-point deterministic regression",
              "evidence_hashes": {f"{n}/{p}": sha256(root / f"{n}_main_{p}/generations.jsonl")
                                  for n in names for p in ("det", "ta", "qwen")}}
    frozen = root / "nomination.json"
    if frozen.exists() and json.loads(frozen.read_text()) != report:
        raise ValueError("nomination changed after fresh benchmark was exposed")
    atomic_json(frozen, report); print(json.dumps(report, indent=2)); return report


def failure_kind(row):
    if row.get("correct"): return "correct"
    response = str(row.get("response", ""))
    tokens = int(row.get("num_generated_tokens", row.get("generated_tokens", 0)) or 0)
    truncated = not bool(row.get("finished", True)) or tokens >= 32768
    parsed = row.get("predicted") not in (None, "")
    tail = response[-4096:]
    chunks = [tail[i:i+160] for i in range(0, len(tail), 160) if len(tail[i:i+160]) > 80]
    loop = truncated and len(chunks) >= 6 and len(set(chunks)) <= len(chunks)*.55
    return "loop_truncation" if loop else "truncation" if truncated else "parse_failure" if not parsed else "finished_wrong"


def audit_failures(root, tag, snapshot):
    values = raw(root, tag); examples = {str(r["example_id"]): r for r in map(json.loads, snapshot.read_text().splitlines())}
    counts, details = {}, []
    for key, row in values.items():
        kind = failure_kind(row); counts[kind] = counts.get(kind, 0)+1
        if kind != "correct":
            details.append({"id": key, "kind": kind, "source": examples[key].get("source"),
                            "problem": examples[key].get("problem"), "gold": examples[key].get("answer"),
                            "problem_type": examples[key].get("metadata", {}).get("problem_type") or examples[key].get("metadata", {}).get("type"),
                            "parsed": row.get("predicted"), "tokens": row.get("num_generated_tokens", row.get("generated_tokens")),
                            "response_head": str(row.get("response", ""))[:800],
                            "response_tail": str(row.get("response", ""))[-2400:]})
    return {"counts": counts, "examples": details}


def collect(root=EVIDENCE):
    screen_report, nomination = json.loads((root/"screen.json").read_text()), json.loads((root/"nomination.json").read_text())
    nominee = nomination["selected"][0] if nomination["selected"] else None
    names = list(CONTROLS)+screen_report["selected"]
    summary = {"format": "eaimath-r36-evidence-v2", "screen": screen_report,
               "nomination": nomination, "physical": {}, "main": {},
               "post_nomination": {}, "failures": {}}
    print("ROUND 36 EVIDENCE\ndesign: architecture grafts + TA-matched stochastic policy + fresh RIMO audit")
    for name in ALL:
        path = root/"physical"/f"{name}.json"
        if path.exists(): summary["physical"][name] = json.loads(path.read_text())
    for name in names:
        summary["main"][name] = {}
        for policy in ("det", "ta", "qwen"):
            metrics = verify(root, f"{name}_main_{policy}", Path("data/r27_reset/checkpoint.jsonl"), 560, policy, 3601)
            summary["main"][name][policy] = metrics
            print(f"{name:14} main/{policy:3} acc={metrics['accuracy']:.4f} parse={metrics['parse_rate']:.4f} trunc={metrics['truncation_rate']:.4f} tok={metrics['mean_generated_tokens']:.0f}")
    for name in list(CONTROLS)+([nominee] if nominee else []):
        summary["post_nomination"][name] = {}
        for seed, snap, suffix in ((3602, Path("data/r36/rimo335.jsonl"), "rimo335_s1"),
                                  (3603, Path("data/r36/contest63.jsonl"), "contest63_s2")):
            tag=f"{name}_{suffix}"; metrics=verify(root, tag, snap, 335 if "335" in suffix else 63, "ta", seed)
            summary["post_nomination"][name][suffix]=metrics
            print(f"{name:14} {suffix:12} acc={metrics['accuracy']:.4f} parse={metrics['parse_rate']:.4f} trunc={metrics['truncation_rate']:.4f}")
        for suffix, snap in (("main_ta", Path("data/r27_reset/checkpoint.jsonl")),
                             ("rimo335_s1", Path("data/r36/rimo335.jsonl"))):
            summary["failures"][f"{name}/{suffix}"] = audit_failures(root, f"{name}_{suffix}", snap)
            audit = summary["failures"][f"{name}/{suffix}"]
            print(f"FAILURES {name}/{suffix}: {json.dumps(audit['counts'], sort_keys=True)}")
            if suffix == "rimo335_s1":
                for row in audit["examples"][:8]:
                    problem = " ".join(str(row["problem"]).split())[:150]
                    tail = " ".join(str(row["response_tail"]).split())[-220:]
                    print(f"  {row['id']} [{row['kind']}; {row['problem_type'] or row['source']}] gold={row['gold']} parsed={row['parsed']} tok={row['tokens']} :: {problem} :: tail={tail}")
    if nominee:
        for suite in ("main_ta", "rimo335_s1", "contest63_s2"):
            summary.setdefault("paired", {})[suite] = paired(raw(root, f"r34_{suite}"), raw(root, f"{nominee}_{suite}"))
            row=summary["paired"][suite]; print(f"{nominee} vs R34 {suite}: +{len(row['gained'])}/-{len(row['lost'])}, net={row['net']:+d}, p={row['exact_mcnemar_p']:.5f}")
    summary["status"] = "COMPLETE"
    atomic_json(root/"archived-summary.json", summary)
    atomic_json(root/"failure-analysis.json", summary["failures"])
    print("ROUND 36 COMPLETE")


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("action", nargs="?", choices=("screen","nominate","collect"), default="collect")
    a=p.parse_args(); {"screen":screen,"nominate":nominate,"collect":collect}[a.action](EVIDENCE)


if __name__ == "__main__": main()
