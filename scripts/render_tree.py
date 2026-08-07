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

# metrics come from the ledger loader so the two formats stay in sync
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
    ],
}

# One tree per submission bucket. The leaderboard scores accuracy *within* a
# band, so each of these is a separate optimization aimed at that band's
# ceiling -- not points on a shared frontier.
BUCKET_TREES: dict[str, dict] = {
    "C": {
        "label": "BUCKET C — 20–40% (1.68–3.36 GB) — essentially solved",
        "note": "aim at 3.30 GB; we are already at the w16 accuracy ceiling",
        "status": "ADOPTED",
        "children": [
            {
                "key": "m4l8a8e4_rp12",
                "label": "m4l8a8e4 @ rp=1.20",
                "note": "0.900 = w16. 0.5 GB of unused headroom under the ceiling",
                "status": "ADOPTED",
                "children": [
                    {"key": "m4l8a8e8_g64", "label": "m4l8a8e8 (g64)", "note": "0.900 at 3.21 GB — also at ceiling", "status": "ADOPTED"},
                    {"label": "spend the spare 0.5 GB", "note": "m4l9a8e8 (3.26) / m5l8a8e4 (3.10) — but 0.90 may be the ceiling", "status": "OPEN"},
                    {"label": "validate on checkpoint tier", "note": "n=560 shrinks the noise floor before we submit", "status": "OPEN"},
                ],
            },
        ],
    },
    "B": {
        "label": "BUCKET B — 10–20% (0.84–1.68 GB) — NOT SOLVED",
        "note": "1.6–3.2 bpw. Best so far is all3 at 0.000. RTN is not enough here",
        "status": "OPEN",
        "children": [
            {"key": "all3", "label": "all3 (RTN 3-bit)", "note": "1.65 GB, collapsed — 98% truncated", "status": "DEAD"},
            {"label": "brevity SFT  <- NEXT", "note": "acc|fin is 1.000 even at 1.89 GB: it answers all it finishes, finishes 2%", "status": "OPEN"},
            {"label": "GPTQ instead of RTN", "note": "error compensation; the biggest untried pure-quantization lever", "status": "OPEN"},
            {"label": "mixed precision by sensitivity", "note": "mlp@3 + lin@8 + attn@8 needs ~2.5 GB — too big; needs mlp@2-3 to work", "status": "OPEN"},
            {"label": "QAT / healing", "note": "published work says mandatory below ~3 bits on SSM layers", "status": "OPEN"},
        ],
    },
    "A": {
        "label": "BUCKET A — ≤10% (≤0.84 GB) — RESEARCH TERRITORY",
        "note": "≤1.6 bpw. Nothing we have tried is remotely close",
        "status": "OPEN",
        "children": [
            {"label": "QTIP / trellis quantization", "note": "procedural codebook, ~0 bytes; the only credible sub-2-bit family", "status": "OPEN"},
            {"label": "tiered embedding", "note": "636M params to ~55 MB via frequency tiering + low-rank backfill", "status": "OPEN"},
            {"label": "QAT on top", "note": "sub-2-bit PTQ collapses on this model size; QAT is not optional", "status": "OPEN"},
            {"label": "structural pruning + distillation", "note": "highest variance; only if the above stalls", "status": "OPEN"},
        ],
    },
}

SHARED = {
    "label": "SHARED FINDINGS (apply to every bucket)",
    "note": "measured once, reused everywhere",
    "status": "ADOPTED",
    "children": [
        {"label": "repetition_penalty must be retuned per config", "note": "bf16 peaks at 1.10, quantized at 1.20; worth +8 pts for zero bytes", "status": "ADOPTED"},
        {"label": "linear_attn@8 is free", "note": "−1.00 GB at no cost; the 2 GB every published checkpoint strands", "status": "ADOPTED"},
        {"label": "embed@4 is free", "note": "−0.94 GB at noise-level cost", "status": "ADOPTED"},
        {"label": "full_attn is the fragile component", "note": "@4 costs 21 pts for 0.44 GB; keep it at 8+", "status": "ADOPTED"},
        {"label": "group_size 64", "note": "no gain on any config, +0.06 GB — rejected", "status": "DEAD"},
        {"label": "accuracy ≈ (1−truncation) × acc|finished", "note": "compression breaks termination, not reasoning", "status": "ADOPTED"},
    ],
}

MARK = {"ADOPTED": "[+]", "DEAD": "[x]", "OPEN": "[ ]"}


def load_metrics() -> dict[str, dict]:
    from eaimath import ledger

    return {r["checkpoint"]: r for r in ledger.load()}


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
    sections = [("Search so far", TREE), ("Shared findings", SHARED)]
    sections += [
        (f"Bucket {name}", tree) for name, tree in
        sorted(BUCKET_TREES.items(), key=lambda kv: kv[0], reverse=True)
    ]
    body = "\n\n".join(
        f"## {title}\n\n```\n" + "\n".join(render(tree, metrics, is_root=True)) + "\n```"
        for title, tree in sections
    )

    OUTPUT.write_text(
        "# Experiment tree\n\n"
        "What we tried, why, and what it settled. `RESULTS.md` has the scores;\n"
        "this has the *shape of the search*, so dead ends stay visible.\n\n"
        "Auto-generated by `scripts/render_tree.py` — topology is declared there,\n"
        "numbers come from the append-only ledgers in `experiments/`.\n\n"
        "`[+]` on the path forward &nbsp; `[x]` measured and rejected &nbsp; "
        "`[ ]` queued\n\n"
        + body + "\n\n"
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
