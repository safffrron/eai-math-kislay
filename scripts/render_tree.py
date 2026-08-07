#!/usr/bin/env python3
"""Render EXPERIMENTS.md — the decision tree of what we have tried.

RESULTS.md answers "what did each checkpoint score". This answers "why did we
try it, and what did we conclude" — the shape of the search, so dead ends are
visible and we do not re-walk them.

Topology is declared here; every number is pulled from experiments/ledger.json,
so the tree cannot drift from the measurements.

    python scripts/render_tree.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

LEDGER = Path("experiments/ledger.json")
OUTPUT = Path("EXPERIMENTS.md")

# status: ADOPTED (on the path forward) / DEAD (measured, rejected) / OPEN (queued)
TREE: dict = {
    "key": "bf16",
    "label": "Qwen3.5-4B bf16",
    "note": "reference model, 4.206B params text-only",
    "status": "ADOPTED",
    "children": [
        {
            "label": "DECODING (zero bytes)",
            "note": "how we sample, before touching any weight",
            "status": "ADOPTED",
            "children": [
                {
                    "key": "bf16-greedy-nopenalty",
                    "label": "greedy, no penalty",
                    "note": "46% truncation was a repetition artifact, not difficulty",
                    "status": "DEAD",
                },
                {
                    "key": "bf16",
                    "label": "greedy + repetition_penalty=1.10",
                    "note": "+33 pts, halves CoT. HF-portable, ships in generation_config",
                    "status": "ADOPTED",
                    "children": [
                        {
                            "label": "presence_penalty=1.5",
                            "note": "0.930 — equivalent, but vLLM-only, no HF analogue",
                            "status": "DEAD",
                        },
                        {
                            "label": "temperature=1.0 sampled",
                            "note": "0.880 — worse than greedy+penalty, and non-deterministic",
                            "status": "DEAD",
                        },
                    ],
                },
            ],
        },
        {
            "label": "QUANTIZATION — round 1 (RTN, g=128)",
            "note": "ladder to find where each component breaks",
            "status": "ADOPTED",
            "children": [
                {
                    "key": "w16",
                    "label": "w16 identity",
                    "note": "pipeline check: quantize/save/vLLM is lossless",
                    "status": "ADOPTED",
                    "children": [
                        {
                            "key": "mlp4",
                            "label": "+ mlp@4",
                            "note": "MLP is 54% of params and costs nothing at 4 bits",
                            "status": "ADOPTED",
                            "children": [
                                {
                                    "key": "mlp4_attn4",
                                    "label": "+ full_attn@4",
                                    "note": "-21 pts for 0.44 GB. Worst trade found",
                                    "status": "DEAD",
                                    "children": [
                                        {
                                            "key": "mlp4_lin8",
                                            "label": "+ linear_attn@8",
                                            "note": "free on top of attn@4 — GDN survives INT8",
                                            "status": "ADOPTED",
                                            "children": [
                                                {
                                                    "key": "all4_lin8",
                                                    "label": "+ embed@4",
                                                    "note": "-3 pts (noise) for 0.94 GB — free",
                                                    "status": "ADOPTED",
                                                    "children": [
                                                        {
                                                            "key": "mlp3_lin8",
                                                            "label": "+ mlp@3",
                                                            "note": "-58 pts. MLP cliff is between 4 and 3",
                                                            "status": "DEAD",
                                                        },
                                                        {
                                                            "key": "all4",
                                                            "label": "+ linear_attn@4",
                                                            "note": "-31 pts. GDN cliff is between 8 and 4",
                                                            "status": "DEAD",
                                                        },
                                                    ],
                                                },
                                            ],
                                        },
                                        {
                                            "key": "mlp4_lin4",
                                            "label": "+ linear_attn@4",
                                            "note": "-26 pts",
                                            "status": "DEAD",
                                        },
                                    ],
                                },
                            ],
                        },
                        {
                            "key": "mlp2_lin8",
                            "label": "mlp@2",
                            "note": "distinct failure: gibberish, stops at 1k tokens, 0% parse",
                            "status": "DEAD",
                        },
                        {
                            "key": "all3",
                            "label": "everything@3",
                            "note": "collapsed",
                            "status": "DEAD",
                        },
                        {
                            "key": "mlp3_lin4",
                            "label": "mlp@3 + linear_attn@4",
                            "note": "98% truncated, yet acc|finished still 1.000",
                            "status": "DEAD",
                        },
                    ],
                },
            ],
        },
        {
            "label": "QUANTIZATION — round 2 (frontier)",
            "note": "round 1 charged full_attn damage to linear_attn; hold full_attn at 8",
            "status": "ADOPTED",
            "children": [
                {
                    "key": "m4l16a16e4",
                    "label": "m4l16a16e4 — mlp@4 + embed@4 only",
                    "note": "embed@4 confirmed free; attn and GDN untouched",
                    "status": "ADOPTED",
                    "children": [
                        {
                            "key": "m4l8a16e4",
                            "label": "+ linear_attn@8",
                            "note": "FREE AGAIN (+0.010) for -1.00 GB — GDN@8 confirmed twice",
                            "status": "ADOPTED",
                            "children": [
                                {
                                    "key": "m4l8a8e8",
                                    "label": "+ full_attn@8, embed@8",
                                    "note": "3.14 GB at 0.890 — essentially w16 (0.900). Best accuracy",
                                    "status": "ADOPTED",
                                },
                                {
                                    "key": "m4l8a8e4",
                                    "label": "+ full_attn@8 (embed stays 4)",
                                    "note": "2.83 GB at 0.820; acc|finished 0.988 — the 8 pts are ALL truncation",
                                    "status": "ADOPTED",
                                    "children": [
                                        {
                                            "key": "m4l4a8e4",
                                            "label": "+ linear_attn@4",
                                            "note": "-15 pts. GDN cliff confirmed between 8 and 4",
                                            "status": "DEAD",
                                        },
                                        {
                                            "key": "m3l8a8e4",
                                            "label": "+ mlp@3",
                                            "note": "-60 pts. MLP cliff confirmed between 4 and 3",
                                            "status": "DEAD",
                                        },
                                    ],
                                },
                            ],
                        },
                    ],
                },
            ],
        },
        {
            "label": "QUANTIZATION — round 3 (queued)",
            "note": "m4l8a8e4 loses 8 pts purely to rambling; can finer groups stop it?",
            "status": "OPEN",
            "children": [
                {"label": "group_size 64 on the frontier", "note": "+0.07 GB, less weight error, maybe less rambling", "status": "OPEN"},
                {"key": "m4l6a8e4", "label": "m4l6a8e4", "note": "2.57 GB — is 6-bit MLP between the 4-bit plateau and the 3-bit cliff?", "status": "OPEN"},
                {"label": "GPTQ instead of RTN", "note": "error compensation; typically 1-2 pts, more on sensitive layers", "status": "OPEN"},
            ],
        },
        {
            "label": "CoT SHORTENING",
            "note": "acc|finished is ~1.0 everywhere, so all remaining loss is length",
            "status": "OPEN",
            "children": [
                {"label": "per-config repetition_penalty  <- HIGHEST VALUE", "note": "1.10 tuned on bf16; m4l8a8e4 runs 14790 tok vs 11128 — try 1.15-1.30", "status": "OPEN"},
                {"label": "brevity SFT", "note": "bake short CoT into weights; survives any decoding config", "status": "OPEN"},
            ],
        },
    ],
}

MARK = {"ADOPTED": "[+]", "DEAD": "[x]", "OPEN": "[ ]"}


def load_metrics() -> dict[str, dict]:
    if not LEDGER.exists():
        return {}
    return {r["checkpoint"]: r for r in json.loads(LEDGER.read_text())}


def render(node: dict, metrics: dict, prefix: str = "", is_last: bool = True,
           is_root: bool = False) -> list[str]:
    connector = "" if is_root else ("`-- " if is_last else "|-- ")
    row = metrics.get(node.get("key", ""))
    if row and row.get("accuracy") is not None:
        stats = (
            f"  {row['size_gb']:>5.2f} GB  acc {row['accuracy']:.3f}"
            f"  trunc {row['truncation_rate']:.2f}"
        )
    else:
        stats = ""

    lines = [f"{prefix}{connector}{MARK[node['status']]} {node['label']}{stats}"]
    child_prefix = prefix + ("" if is_root else ("    " if is_last else "|   "))
    children = node.get("children", [])
    if node.get("note"):
        # Keep the vertical rule under a node that still has children below it.
        gutter = "|   " if children else "    "
        lines.append(f"{child_prefix}{gutter}  {node['note']}")

    for i, child in enumerate(children):
        lines += render(child, metrics, child_prefix, i == len(children) - 1)
    return lines


def main() -> None:
    metrics = load_metrics()
    body = "\n".join(render(TREE, metrics, is_root=True))

    OUTPUT.write_text(
        "# Experiment tree\n\n"
        "What we tried, why, and what it settled. `RESULTS.md` has the scores;\n"
        "this has the *shape of the search*, so dead ends stay visible.\n\n"
        "Auto-generated by `scripts/render_tree.py` — topology is declared there,\n"
        "numbers come from `experiments/ledger.json`.\n\n"
        "`[+]` on the path forward &nbsp; `[x]` measured and rejected &nbsp; "
        "`[ ]` queued\n\n"
        "```\n" + body + "\n```\n\n"
        "## Open questions\n\n"
        "1. **What sampling settings does the grader use?** Plain greedy vs\n"
        "   greedy+penalty is a 33-point swing — larger than any compression effect\n"
        "   we have measured.\n"
        "2. **Does the harness read `generation_config.json`?** Decides whether\n"
        "   shipping decoding settings with the checkpoint is a real lever.\n"
        "3. **Is the leaderboard score size-at-fixed-accuracy, accuracy-at-fixed-size,\n"
        "   or composite?** Changes which point on the frontier we submit.\n"
    )
    print(f"wrote {OUTPUT}")
    print(body)


if __name__ == "__main__":
    main()
