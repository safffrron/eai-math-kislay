#!/usr/bin/env python3
"""Render docs/generated/EXPERIMENTS.md — the decision tree of what we tried.

docs/generated/RESULTS.md answers "what did each checkpoint score". This
answers "why did we try it, and what did we conclude" — the shape of the search,
so dead ends are visible and we do not re-walk them.

Topology is declared here; every number is pulled from the per-checkpoint records
under experiments/records/, so the tree cannot drift from the measurements.

The *notes* can still drift, and have: a later round can overturn an earlier
round's conclusion. When that happens, correct the old note in place and say what
overturned it — do not delete the node. A retracted conclusion we can see is
worth more than a clean tree.

    python scripts/render_tree.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

# metrics come from the ledger loader so the two formats stay in sync
OUTPUT = Path("docs/generated/EXPERIMENTS.md")

# status: ADOPTED (on the path forward) / BUILT (implemented, not run) / DEAD / OPEN
TREE: dict = {
    "key": "bf16_rp120",
    "label": "Qwen3.5-4B bf16",
    "note": "reference model, 4.206B params text-only. Every row below is quoted against this",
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
                    "key": "bf16_rp110",
                    "label": "greedy + repetition_penalty=1.10",
                    "note": "0.900, and EXACTLY equal to w16 on acc/trunc/tokens — the "
                            "quantize/save/load path is lossless to 4 figures",
                    "status": "DEAD",
                },
                {
                    "key": "bf16_rp120",
                    "label": "greedy + repetition_penalty=1.20   <- bf16's actual optimum",
                    "note": "0.940, acc|finished 1.000. ~+30 pts over greedy for zero bytes",
                    "status": "ADOPTED",
                    "children": [
                        {
                            "label": "presence_penalty=1.5",
                            "note": "0.930 — equivalent, but vLLM-only, no HF analogue",
                            "status": "DEAD",
                        },
                        {
                            "label": "temperature=1.0 sampled",
                            "note": "Historical n=100 was .880, but TA later confirmed official evaluation mandates T=1, thinking and 32k. It is now a required policy, not a rejected accuracy knob; undisclosed top-p/top-k/penalties remain uncertain",
                            "status": "ADOPTED",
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
                                                    "note": "-3 pts read as noise. Round 4 called this wrong; round 5 showed it depends on the MLP bits",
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
                                                            "note": "-31 pts read as a GDN cliff; RETRACTED — it was full_attn@4 above",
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
                    "note": "embed@4 looked free a second time; still wrong (round 4)",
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
                                            "note": "-15 pts at rp=1.10; RETRACTED — rp=1.20 lifts it to 0.750",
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
            "label": "QUANTIZATION — round 3 (retune the penalty per config)",
            "note": "rp=1.20 beats 1.10 on every config INCLUDING bf16 — 1.10 was just a bad default",
            "status": "ADOPTED",
            "children": [
                {
                    "key": "m4l8a8e4_rp12",
                    "label": "m4l8a8e4 @ rp=1.20",
                    "note": "0.820 -> 0.900 for zero bytes. w16 accuracy at 2.83 GB",
                    "status": "ADOPTED",
                },
                {
                    "key": "m4l8a8e8_g64",
                    "label": "group_size 64",
                    "note": "flat on three configs and +0.06 GB — rejected",
                    "status": "DEAD",
                },
            ],
        },
        {
            "label": "QUANTIZATION — round 4 (push GDN down, buy embed back)",
            "note": "with full_attn held at 8 the GDN cliff disappears; all rows at rp=1.20",
            "status": "ADOPTED",
            "children": [
                {
                    "key": "m4l6a8e8_rp12",
                    "label": "linear_attn@6 + embed@8",
                    "note": "2.89 GB at 0.920 — best at the time; round 5 beat it on both axes",
                    "status": "ADOPTED",
                    "children": [
                        {
                            "key": "m4l6a8e4_rp12",
                            "label": "same, embed dropped to 4",
                            "note": "-8 pts for -0.32 GB — this is what kills 'embed@4 is free'",
                            "status": "DEAD",
                        },
                        {
                            "key": "m4l5a8e4_rp12",
                            "label": "linear_attn@5",
                            "note": "0.860 — GDN survives 5 bits. No cliff anywhere above 4",
                            "status": "ADOPTED",
                        },
                        {
                            "key": "m4l4a8e4_rp12",
                            "label": "linear_attn@4",
                            "note": "0.750 — the real GDN edge, 37 pts above what round 1 claimed",
                            "status": "DEAD",
                        },
                    ],
                },
            ],
        },
        {
            "label": "QUANTIZATION — round 7 (buckets A and B, overnight)",
            "note": "five phases, ~6 h. Closed every RTN route into bucket B and revised law 1",
            "status": "ADOPTED",
            "children": [
                {
                    "key": "m3l6a8e8_rp12",
                    "label": "mlp@3 with EVERYTHING else healthy",
                    "note": "0.300 at 2.61 GB vs 0.920 at mlp@4 — badly damaged but NOT collapsed",
                    "status": "ADOPTED",
                    "children": [
                        {
                            "key": "m3l6a8e8_rp135",
                            "label": "same weights, rp raised to 1.35",
                            "note": "0.300 -> 0.030. Over-penalising costs 27 pts: the optimum is a peak, not a ramp",
                            "status": "DEAD",
                        },
                        {
                            "key": "m3l3a8e8_rp12",
                            "label": "+ GDN down to 3 as well",
                            "note": "0.000. mlp@3 survives; mlp@3 AND lin@3 together do not",
                            "status": "DEAD",
                        },
                    ],
                },
                {
                    "key": "all3_rp15",
                    "label": "all3 @ rp=1.50",
                    "note": "trunc 0.98->0.66, tokens 32120->24786, accuracy STILL 0.000. Finishes 34%, gets 0",
                    "status": "DEAD",
                },
                {
                    "key": "m3l3a8e8_g64_rp12",
                    "label": "3-bit at group size 64",
                    "note": "0.000. Finer groups do not rescue 3-bit RTN either",
                    "status": "DEAD",
                },
                {
                    "key": "m4l6a8e4_rp12_sh4",
                    "label": "4x MLP sharing, no recovery training",
                    "note": "1.81 GB, 0.000 at trunc 0.46 — finishes half, gets none. Structural damage, not rambling",
                    "status": "DEAD",
                },
                {
                    "label": "vocabulary probe — first run invalid; corrected in round 8",
                    "note": "new curve uses 685 verified CoT traces: no detectable loss from 65k down to 30k",
                    "status": "ADOPTED",
                },
            ],
        },
        {
            "label": "QUANTIZATION — round 5 (spend bucket C's headroom)",
            "note": "mlp@5 is the knob. It reaches bf16 exactly and RETRACTS round 4's embed finding",
            "status": "ADOPTED",
            "children": [
                {
                    "key": "m5l6a8e4_rp12",
                    "label": "mlp@5 + linear_attn@6 + embed@4   <- SUBMIT THIS",
                    "note": "2.86 GB at 0.950 = bf16 exactly, on FEWER tokens than bf16 (10838 vs 11128)",
                    "status": "ADOPTED",
                    "children": [
                        {
                            "key": "m5l6a8e8_rp12",
                            "label": "same, embed back up to 8",
                            "note": "0.950 too — identical. embed@4 was free all along AT mlp@5",
                            "status": "ADOPTED",
                        },
                        {
                            "key": "m4l8a8e8_rp12",
                            "label": "mlp back to 4, everything else at 8",
                            "note": "0.920 for MORE bytes — no amount of other precision buys back mlp@4",
                            "status": "DEAD",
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
        "label": "BUCKET C — 20–40% — HISTORICAL .946 / FROZEN RESET .916",
        "note": "Round 27 confirms the retained R18 artifact at .916 on frozen n=560 with exact gate replay; the .946 mechanism still does not independently replicate",
        "status": "ADOPTED",
        "children": [
            {
                "key": "m5l6a8e4_rp12",
                "label": "m5l6a8e4 @ rp=1.20   <- SUBMIT THIS",
                "note": "2.86 GB / 0.950 gate, 0.905 on n=560. 2.94x, and 0.50 GB of margin on the size question",
                "status": "ADOPTED",
                "children": [
                    {"key": "m5l6a8e4_rp12_checkpoint", "label": "the same, on 560 problems", "note": "aime25 0.633 / hmmt 0.500 / math500 0.946. acc|finished 1.000 on AIME — pure budget loss", "status": "ADOPTED"},
                    {"key": "m5l6a8e8_rp12_checkpoint", "label": "m5l6a8e8 on 560 problems", "note": "0.912 overall but LOSES the hard tail by 5 of 60 — the aggregate is 89% MATH-500", "status": "DEAD"},
                    {"label": "budget-forced </think> / marker decoding", "note": "CLOSED as a submission-model experiment: it depends on custom decoding intervention, while ordinary repetition penalties and Round-19 EOS/final-answer rankings already failed to improve the physical frontier", "status": "DEAD"},
                    {"label": "settle the on-disk size question FIRST", "note": "RESOLVED by the course clarification and two accepted weekly uploads: compression is the submitted checkpoint size, with every reconstruction side file charged", "status": "ADOPTED"},
                    {"key": "r12_short2500_c_checkpoint", "label": "Round 12: short2500 m5l6a8e4 <- NEW C FRONTIER", "note": "2.857 GB / 0.916 on n=560; learned brevity survives compression and cuts truncation to 0.052", "status": "ADOPTED"},
                    {"key": "r12_balanced6000_c_checkpoint", "label": "Round 12: balanced6000 m5l6a8e4", "note": "0.914; healthy but two problems below short2500", "status": "DEAD"},
                    {"key": "r12_paro_int4_checkpoint", "label": "Round 12: official Qwen3.5 PARO INT4 control", "note": "0.886 on n=560 and public 3.82 GB repository; rejected", "status": "DEAD"},
                    {"key": "r12_hadamard_c_checkpoint", "label": "Round 12: Hadamard coefficient coding", "note": "0.887; fixed transform loses to ordinary m5l6a8e4", "status": "DEAD"},
                    {"key": "r12_short2500_gauge_c_checkpoint", "label": "Round 12: exact SwiGLU gauge", "note": "0.909 vs ordinary short2500 0.916; zero-byte symmetry does not improve this quantizer", "status": "DEAD"},
                    {"key": "r13_short_c_activation_checkpoint", "label": "Round 13: short-source activation allocator", "note": "3.349 GB / .923; activation-weighted rate distortion beats weight MSE .914", "status": "ADOPTED"},
                    {"key": "r14_short_c_block64_checkpoint", "label": "Round 14: row-block-64 activation allocator", "note": "3.350 GB / .929 expanded; block16=.925 and block4=.921", "status": "ADOPTED"},
                    {
                        "key": "r15_c_seq_seed1501_b64_checkpoint",
                        "label": "Round 15: independent block-64 sensitivity seeds",
                        "note": "seed1501=.930 and seed1502=.927 confirm the expanded mechanism; one-problem lead is not meaningful",
                        "status": "ADOPTED",
                        "children": [
                            {"key": "r15_c_seq_consensus_b64_checkpoint", "label": "equal-mean sensitivity consensus", "note": ".920; more raw moments did not improve this discrete allocation", "status": "DEAD"},
                            {"key": "r15_c_seq_consensus_b32_checkpoint", "label": "consensus block32 / block128", "note": "both .918; finer and coarser selectors rejected", "status": "DEAD"},
                            {"key": "r15_c_boundary_blend_b64_checkpoint", "label": "first/last-position boundary blend", "note": ".912; position proxy rejected", "status": "DEAD"},
                            {
                                "key": "r16_c_physical_raw_seed1501_checkpoint",
                                "label": "Round 16: raw physical seed1501 <- PHYSICAL FRONTIER",
                                "note": "3.350409 GB / .932; physical packing reproduces the expanded mechanism",
                                "status": "ADOPTED",
                                "children": [
                                    {"key": "r16_c_physical_pow2_seed1501_checkpoint", "label": "same-byte power-of-two scale normalization", "note": ".923; raw-only=16 vs pow2-only=11 (p=.442), no accuracy or scale-error upside", "status": "DEAD"},
                                    {
                                        "key": "r17_c_fisher_b3359_checkpoint",
                                        "label": "Round 17: Fisher importance x physical headroom",
                                        "note": "best row .925; none beats .932. Fresh activation-3359 falls to .909 with paired p=.035",
                                        "status": "DEAD",
                                        "children": [
                                            {"key": "r17_c_act_b3359_checkpoint", "label": "activation at 3.359 GB", "note": ".909; blind headroom spending through global reallocation is significantly harmful", "status": "DEAD"},
                                            {"key": "r17_c_fisher_b3350_checkpoint", "label": "Fisher at matched 3.350 GB", "note": ".912; output gradients do not replace the activation objective", "status": "DEAD"},
                                            {"key": "r17_c_fisher_sqrt_b3359_checkpoint", "label": "tempered Fisher at 3.359 GB", "note": ".921; shrinkage does not beat raw Fisher", "status": "DEAD"},
                                        ],
                                    },
                                    {
                                        "key": "r18_c_nested_tail_checkpoint",
                                        "label": "Round 18: answer-tail Fisher successive refinement <- BEST OBSERVED",
                                        "note": "3.359426 GB / .946 historically; Round 27 frozen checkpoint .916 with exact replay. Retain the artifact as stable, not the non-replicating allocation rule",
                                        "status": "ADOPTED",
                                        "children": [
                                            {"key": "r18_c_nested_act_checkpoint", "label": "activation-ranked monotonic upgrades", "note": ".909; freezing widths alone does not rescue a poor ranking", "status": "DEAD"},
                                            {"key": "r18_c_nested_weight_checkpoint", "label": "weight-error-ranked monotonic upgrades", "note": ".911; location matters more than nominal added precision", "status": "DEAD"},
                                            {"key": "r18_c_nested_fisher_checkpoint", "label": "full-completion Fisher upgrades", "note": ".925; shares 173 blocks with tail Fisher (J=.684) but misses its answer-specific gain", "status": "DEAD"},
                                            {
                                                "label": "Round 19: independent tail replication / consensus / EOS / final bytes",
                                                "note": "CLOSED: .914/.923/.927/.923, all below R16 .932 and R18 .946. Three are paired-significant regressions; tail-plus proves even monotonic precision can hurt generation",
                                                "status": "DEAD",
                                                "children": [
                                                    {"label": "Round 24 two-sided KronQ premise screen", "note": "−71.60% activation-MSE gain and −28.68% recurrence gain; rejected before generation", "status": "DEAD"},
                                                    {"label": "learned neural weight codec", "note": "Round 25 FAILED: candidate NMSE .1443 versus W4 baseline .00865 (16.7x the MSE); close this hyperprior architecture", "status": "DEAD"},
                                                    {"label": "ExTernD expanded-rank ternary C", "note": "Round 24 factor proxy had catastrophic activation/recurrence error; closed before whole-model generation", "status": "DEAD"},
                                                ],
                                            },
                                            {
                                                "key": "r23_c_w01_block64_checkpoint",
                                                "label": "Round 23: matched Week-2 checkpoint selection",
                                                "note": "Week-1 C wins checkpoint .929 vs R18/R16 .918/.918, but R18 wins holdout .603 vs .492 with 8/1 flips (p=.039). Protocol winner and robustness winner diverge",
                                                "status": "ADOPTED",
                                                "children": [
                                                    {"key": "r23_c_r18_tail_checkpoint", "label": "R18 exact artifact on matched evaluator", "note": ".918 checkpoint / .603 holdout; selected and submitted in Week 2 by a documented cross-year robustness override", "status": "ADOPTED"},
                                                    {"key": "r23_c_r16_raw_checkpoint", "label": "R16 robust artifact on matched evaluator", "note": ".918 checkpoint / .524 holdout; gate-best .970, neither decision frontier", "status": "DEAD"},
                                                    {"label": "Round 27 immutable reset", "note": "R18 C=.916 checkpoint and .950 gate; exact gate repeat and identical explicit/implicit EOS outputs. 65k raises hard accuracy .583→.650", "status": "ADOPTED"},
                                                ],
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
    },
    "B": {
        "label": "BUCKET B — TA20% conservative 1,728MB — tile/KL contenders; Week08 tile selected",
        "note": "R43 main tile515/560, KL510, Week5 control503; fresh GSM84.875/85.875/85.375%. No overall dominance, main gain MATH500-led. Current packages fit; Week08 tile official-script verification reported successful, not a new TA score. R34/x_gdn historical research reserves exceed current TA20%; older nodes preserve their original contract",
        "status": "ADOPTED",
        "children": [
            {"key": "all3", "label": "all3 (RTN 3-bit)", "note": "0.000 at every penalty from 1.10 to 1.50 — decoding is exhausted here", "status": "DEAD"},
            {"label": "the band forces a broken component (plan_configs)", "note": "at full vocab everything that fits needs mlp@2 (total failure) or attn@3 (-21 pts at 4)", "status": "ADOPTED"},
            {"label": "3-bit MLP survives RTN at 0.300", "note": "ROUND 7: not the zero we assumed. A quantizer that recovers HALF the gap clears the band", "status": "ADOPTED"},
            {"label": "3-bit GDN on top of it does not", "note": "ROUND 7: m3l3a8e8 = 0.000. GDN is the component to protect when bits get scarce", "status": "DEAD"},
            {"label": "finer quantization groups", "note": "ROUND 7: g=64 at 3 bits scores 0.000. Rejected at 4-6 bits AND at 3", "status": "DEAD"},
            {"label": "better decoding", "note": "ROUND 7: exhausted. Cuts truncation, buys no accuracy on a structurally broken model", "status": "DEAD"},
            {"key": "gptq_m3l3a8e8_gar_rp12", "label": "GPTQ m3l3a8e8 — exact RTN control recovered", "note": "2.23 GB / 0.860 vs exact RTN recipe 0.000. The 3-bit cliff was method-induced", "status": "ADOPTED"},
            {"key": "gptq_m3l4a8e8_gar_rp12", "label": "best GPTQ quality probe", "note": "2.36 GB / 0.910, only 3 points below re-measured bf16", "status": "ADOPTED"},
            {"label": "corrected vocabulary curve", "note": "65k/49k/32k/30k = 0.920/0.920/0.930/0.950; no detectable loss, not evidence that smaller is better", "status": "ADOPTED"},
            {
                "key": "b0_zero_rp12",
                "label": "B0: exact-code GPTQ m3l3a8e8 + stored 30k embedding rows",
                "note": "ROUND 9: 1,664,393,290 bytes / 0.780 gate; 18.0 MB inside the conservative ceiling",
                "status": "ADOPTED",
                "children": [
                    {"key": "b0_zero_checkpoint_rp12", "label": "same physical artifact on 560 problems", "note": "0.786; (1-trunc) x acc|finished = 0.779, so the remaining loss is mostly termination", "status": "ADOPTED"},
                    {"key": "b0_zero_nomask_n30_rp12", "label": "zero fill without explicit vLLM mask", "note": "0.767, tied with the fixed-set zero control on the first 30", "status": "ADOPTED"},
                    {"key": "b0_mean_n30_rp12", "label": "mean omitted-row fill", "note": "0.767, exactly tied with zero; constant reconstruction rejected", "status": "DEAD"},
                    {"key": "b0_base_n30_rp12", "label": "original base omitted-row fill", "note": "INVALID but diagnostic: 0.833 vs 0.767 suggests input rows matter; only n=30", "status": "DEAD"},
                ],
            },
            {
                "key": "r10_b2_pf36_rp120",
                "label": "Round 10: problem-first 30k/36k x rp 1.15/1.20/1.25",
                "note": "gate selected 36k/rp1.20 at 0.810; n=560 is the truth",
                "status": "ADOPTED",
                "children": [
                    {"key": "r10_b2_pf36_checkpoint_rp120", "label": "selected 36k physical artifact on n=560", "note": "0.787 vs Round 9's 0.786: one problem, effectively tied. Extra 15.65 MB did not buy accuracy", "status": "ADOPTED"},
                    {"key": "r10_b2_pf36_rp125", "label": "rp=1.25 over-penalty control", "note": "truncation 0.18→0.14, but acc|finished 0.988→0.860; shorter and worse", "status": "DEAD"},
                    {"key": "r12_short2500_b_token_checkpoint", "label": "Round 12: short2500 + tokenizer-predictive fill <- NEW B FRONTIER", "note": "0.834 on n=560 vs zero fill 0.814; 701,760-byte predictor earns its storage", "status": "ADOPTED"},
                    {"label": "Round 12: exact entropy audit", "note": "about 101.18 MB exact zlib saving and 114.25 MB zero-order headroom; physical reinvestment earned", "status": "ADOPTED"},
                    {"key": "r13_b_m3l4a8_body_checkpoint", "label": "Round 13: physical W3/W4/W8 zlib reinvestment", "note": "1.626 GB / .879; frozen base and former physical B frontier", "status": "ADOPTED"},
                    {"label": "Round 14: more rows / W9+ attention", "note": "best .868 under the historical ceiling; W10/W11 were size-rejected before generation. Round 34 reopens only those newly legal capacity premises", "status": "DEAD"},
                    {
                        "key": "r15_b_qadapt_uniform_checkpoint",
                        "label": "Round 15: hard-target quantized-source recovery",
                        "note": "uniform/tail=.841, boundary=.838, early=.832; all rejected versus .879",
                        "status": "DEAD",
                        "children": [
                            {"key": "r15_b_qadapt_tail_checkpoint", "label": "tail weighting", "note": "acc|finished .955 but truncation .120; trades failure modes without improving total accuracy", "status": "DEAD"},
                            {"key": "r15_b_qadapt_boundary_checkpoint", "label": "boundary weighting", "note": "best truncation .093 but acc|finished .921", "status": "DEAD"},
                            {
                                "key": "r16_b_adapt_uniform_seed0_checkpoint",
                                "label": "Round 16: calibration/adaptation causal controls",
                                "note": "seed1505 improves unchanged rebuild .857→.870; adaptation ties .879 before GPTQ then falls to .841 after it (paired p=.011)",
                                "status": "DEAD",
                            },
                            {
                                "key": "r18_b_postq_jsd_r8_checkpoint",
                                "label": "Round 18: charged post-quantization grouped JSD <- HISTORICAL FRONTIER",
                                "note": "1.657231 GB / .896 historically and Week-2 submission; Round 27 scores .852 versus R13 .880, so the claimed adapter advantage is demoted",
                                "status": "DEAD",
                                "children": [
                                    {"key": "r18_b_postq_hard_r8_checkpoint", "label": "hard CE", "note": ".850 and paired-significant regression (p=.044); hard labels are the wrong recovery signal", "status": "DEAD"},
                                    {"key": "r18_b_postq_kl_r8_checkpoint", "label": "forward KL", "note": ".879 with 23/23 paired flips; exactly ties the incumbent", "status": "DEAD"},
                                    {"key": "r18_b_postq_mixed_r8_checkpoint", "label": "50/50 hard CE + KL", "note": ".887; positive but superseded by JSD", "status": "DEAD"},
                                    {
                                        "label": "Round 19: best-step JSD x rank/cache/position",
                                        "note": "rank8=.891 statistically ties .896; rank14=.863 significantly regresses despite lower loss; top100=.887 and tail=.893 rescue rank14 but not the frontier. Training loss is not a checkpoint selector",
                                        "status": "ADOPTED",
                                        "children": [
                                            {
                                                "key": "r20_b_r8_k64_uniform_checkpoint",
                                                "label": "Round 20: held-out cache x position + structural allocation",
                                                "note": "best=.886, below .896. Held-out step changes are negligible; top100, fixed tailboost and MLP-only fail. Attention/GDN-only=.880 with better termination but no accuracy gain",
                                                "status": "DEAD",
                                                "children": [
                                                    {"key": "r20_b_r8_k64_tailboost_checkpoint", "label": "top64 + 2x tail", "note": ".864 and paired-significant regression vs R18; tail emphasis is not robust", "status": "DEAD"},
                                                    {"key": "r20_b_r8_k100_uniform_checkpoint", "label": "top100/T1 uniform", "note": ".868 despite .9988 teacher mass; cache fidelity is not the bottleneck", "status": "DEAD"},
                                                    {"key": "r20_b_r8_k100_tailboost_checkpoint", "label": "top100/T1 + 2x tail", "note": ".873; neither main effect nor interaction improves the frontier", "status": "DEAD"},
                                                    {"key": "r20_b_r16_mlp_tailboost_checkpoint", "label": "rank16 MLP-only", "note": ".864 with the lowest held-out JSD; teacher loss cannot rank target architectures", "status": "DEAD"},
                                                    {"key": "r20_b_r16_attn_tailboost_checkpoint", "label": "rank16 attention/GDN-only", "note": ".880, trunc=.039 and shortest generations; weak structural hint only", "status": "DEAD"},
                                                ],
                                            },
                                            {
                                                "label": "Round 21: deterministic frozen-grid correction",
                                                "note": "CLOSED: best=.870 versus R18 .896. At 4x, MLP changes zero codes and GDN only 103; nearest rounding erases the learned body update. The exact no-change control scores .843 versus historical .879 and exposes run variance",
                                                "status": "DEAD",
                                                "children": [
                                                    {
                                                        "label": "Round 22: unbiased stochastic sub-grid correction",
                                                        "note": "CLOSED as an improvement: best seed=.891 and tied to R18 .896, but matched gain-1 seeds span .871-.891 and gain is non-monotonic. It proves adapter-free code absorption is possible, not reliably selectable",
                                                        "status": "DEAD",
                                                    }
                                                ],
                                            },
                                            {
                                                "key": "r23_b_r18_jsd_checkpoint",
                                                "label": "Round 23: matched Week-2 B selection",
                                                "note": "R18 JSD .871 vs R13 .850 selected Week 2; Round 27 later reverses this ordering, so this remains submission history rather than the research control",
                                                "status": "DEAD",
                                                "children": [
                                                    {"key": "r23_b_r13_base_checkpoint", "label": "adapter-free R13 fallback", "note": ".850 checkpoint, .460 holdout; simpler representation but loses the frozen selection metric", "status": "DEAD"},
                                                ],
                                            },
                                            {"label": "Round 24 KronQ W2/W3 premise screen", "note": "two-sided diagonal proxy worsened both activation error and recurrence drift", "status": "DEAD"},
                                            {"label": "Round 24 parity-lattice proxy screen", "note": "75.40% local activation-MSE gain and 45.92% recurrence gain, but whole model scored 0/30; this proxy recipe failed, not canonical QTIP/YAQA/EXL3", "status": "DEAD"},
                                            {"label": "Canonical QTIP / YAQA / EXL3 coverage gap", "note": "R48 untuned QTIP is now measured and advances B. YAQA/EXL3 and full QTIP SU/SV tuning remain unbuilt; R49 tests only native fixed-code channel gains. R24 parity-lattice proxy does not close these methods", "status": "OPEN"},
                                            {"label": "R48 QTIP full-Hessian native-Qwen port", "note": "MEASURED B frontier: L16 main516/560,GSM370/400,fresh989/1024 vs tile507/343/949; contest69vs71/126 not improved. C521/383/990, cold A0. Exact upstream3INST/V1 LDLQ/tail-biting Viterbi and offline inverse. No SU/SV finetuning or deployed CUDA kernel", "status": "ADOPTED"},
                                            {
                                                "label": "Round 25: direct realized GPTQ code QAT",
                                                "note": "MECHANISM WORKS, FRONTIER FAILED: all four 1.6265-GB artifacts directly serialize trained integer maps. GDN rank8/tail wins n=100 at .910 but falls to .861 at n=560 versus same-run R18 .889; close rank/radius/scope tuning of this proposal",
                                                "status": "DEAD",
                                            },
                                            {
                                                "label": "Round 21: AAAC dual W4 GDN codebooks",
                                                "note": "CLOSED after Round 22: activation weighting lowers local distortion, and LZMA solves the size miss, but every physical codebook row significantly regresses",
                                                "status": "DEAD",
                                                "children": [
                                                    {
                                                        "label": "Round 22: entropy codec and GDN-family selection",
                                                        "note": "CLOSED: LZMA makes full AAAC fit at 1.667 GB, but all five rows=.836-.861 and significantly lose to R18 despite 25-43% lower selected MSE. Z+out is best but no family contrast is decisive",
                                                        "status": "DEAD",
                                                    }
                                                ],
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
                "label": "Round 27 immutable measurement reset",
                "note": "Frozen n=560: BF16 .943, R13 .880, R18 JSD .852, C .916. B repeat moves .860→.890 and all responses change; do not select small B deltas until runtime/mask variance is isolated",
                "status": "ADOPTED",
                "children": [
                    {"label": "R13 adapter-free robust control", "note": "1.626482 GB base; .880 checkpoint and .575 mean across two sampled 65k seeds", "status": "ADOPTED"},
                    {"label": "R18 grouped-JSD reset", "note": "1.657231 GB package; .852 checkpoint and .567 sampled mean. Historical gain does not replicate", "status": "DEAD"},
                    {"label": "65k hard termination", "note": "B .350→.450 and truncation .317→.150; high output cap is a real accuracy lever", "status": "ADOPTED"},
                ],
            },
            {
                "label": "Round 28: exact-format full-grid QAD campaign",
                "note": "COMPLETE 92/92 in 7h57m. Repeated n=560: R13 .8714, global Fourier .8598, confidence-Fourier .8688. No frontier moves",
                "status": "DEAD",
                "children": [
                    {"label": "scale-only / frozen-code exact-grid arm", "note": "0 code changes; weighted MSE -1.75% through scales, but n=30 .833 and no promotion", "status": "DEAD"},
                    {"label": "all-matrix fixed-scale STE and Fourier arms", "note": "STE moves 1,587/3.27B codes; Fourier variants move 3 and 1. Mechanism is effectively unchanged", "status": "DEAD"},
                    {"label": "whole-sequence full-grid teacher-JSD arms", "note": "All four select step zero, change no physical codes and leave held-out JSD unchanged", "status": "DEAD"},
                    {"label": "CKA plus GDN-state trajectory QAD", "note": "architecture-specific arm; train against internal geometry and recurrent drift rather than use them only as local proxies", "status": "OPEN"},
                    {"label": "student-prefix on-policy QAD", "note": "CLOSED under this branch: the required healthy ordinary-QAD winner never materialized", "status": "DEAD"},
                ],
            },
            {
                "label": "Round 28 breadth: architecture and representation reset",
                "note": "Round 29 physicalizes every promoted proxy. No representation beats matched R13",
                "status": "DEAD",
                "children": [
                    {"label": "ASTC 6x6 fixed blocks", "note": "Physical ASTC-20 is nearly neutral but trails R13 966/1120 to 968/1120 with worse termination; ASTC-50 is 12.9 MB oversize", "status": "DEAD"},
                    {"label": "coupled structured pruning", "note": "Width 7296 remains coherent and frees 88.7 MB but loses 50/1120; only prune→distill→W4 remains open", "status": "ADOPTED"},
                    {"label": "SLiM 2:4 plus correction", "note": "Physical rank-8/rank-32 ports score 1/30 and 0/30; close post-hoc rank/seed tuning", "status": "DEAD"},
                    {"label": "independent tile entropy", "note": "Exact 1 MiB tile-rANS round-trips but is 1,025,138 bytes larger than zlib", "status": "DEAD"},
                    {"label": "PATCH adaptive tile sparsity", "note": "Rank 32 improves to 6/30 but remains incoherent; local RMSE gain does not rescue generation", "status": "DEAD"},
                    {"label": "Lift / Schur / signed transform / super-weight screens", "note": "fail their frozen project-native proxy gates; no physical promotion", "status": "DEAD"},
                ],
            },
            {
                "label": "Round 29: post-exhaustion physical frontier",
                "note": "COMPLETE 78/78 in 12h58m. R13 .8643 beats ASTC-20 .8625 and width-7296 .8196; no frontier moves",
                "status": "DEAD",
                "children": [
                    {"label": "structured subnet behavioral distillation", "note": "Promoted into Round 30 with five physically charged recovery mechanisms and matched controls", "status": "ADOPTED"},
                ],
            },
            {
                "label": "Round 30: physical structured-subnet recovery",
                "note": "COMPLETE 63/63 in 15h33m. R13 965/1120 beats width7296 937, continuous JSD 926 and progressive KL 908; no frontier moves",
                "status": "DEAD",
                "children": [
                    {"label": "exact-code forward KL", "note": "Selects step zero, changes no stored code and has no held-out gain", "status": "DEAD"},
                    {"label": "KL plus hard labels", "note": "Slightly lower KL but still step zero, zero code motion and no held-out gain", "status": "DEAD"},
                    {"label": "late-layer geometry/eRank guard", "note": "RED-inspired guard does not unblock the grid: step zero and zero code motion", "status": "DEAD"},
                    {"label": "continuous JSD then W4 repack", "note": "Moves 3.40% of codes and improves proxy 37.3%, then scores 926/1120 versus unrecovered width 937; proves proxy misalignment", "status": "DEAD"},
                    {"label": "progressive 8064→7680→7296 KL", "note": "Moves 3.01% cumulatively but no proxy gain; 908/1120 and worst termination", "status": "DEAD"},
                    {"label": "student-visited long-horizon behavioral training", "note": "R31's provisional +24/1120 contracts in R32 and reverses in deterministic R33. Corrected larger-population true-tail learning remains distinct and open", "status": "OPEN"},
                ],
            },
            {
                "label": "Round 31: on-policy concise self-distillation",
                "note": "Historical provisional gain: identity GKD 984/1120 vs R13 960. R32 shrinks the gain and deterministic R33 reverses it, 484/560 vs 493; no robust replacement",
                "status": "DEAD",
                "children": [
                    {"label": "identity-teacher GKD", "note": "PROVISIONAL CLAIM RETRACTED: R32 +6/1120 is not significant; R33 deterministic 484/560 and 27/60 trail R13 493/560 and 29/60", "status": "DEAD"},
                    {"label": "CRISP concise reverse-KL", "note": "1e-6 reaches .845 at n=100; 5e-6 stops at n=30. Concise conditioning does not transfer", "status": "DEAD"},
                    {"label": "adaptive concision and JSD controls", "note": "adaptive wins n=30 at .967 then falls to .8482 at n=560; JSD stops at .800 n=30", "status": "DEAD"},
                    {"label": "response-aligned hidden trajectory", "note": "tested hidden-horizon bridge scores .833 at n=30; direct recurrent GDN-state supervision remains distinct and open", "status": "DEAD"},
                    {"label": "iterative policy refresh", "note": "second student rollout and refreshed concise teacher score .800 at n=30; close this iteration at the tested budget", "status": "DEAD"},
                ],
            },
            {
                "label": "Round 32: reliability-aware identity OPD",
                "note": "COMPLETE 91/91 in 11h13m. Replication and frozen R31 both 972/1120 versus R13 966; 59/53 paired flips, p=.637, so no frontier moves",
                "status": "DEAD",
                "children": [
                    {"label": "independent identity-GKD replication", "note": "Frontier not reproduced: 972/1120 ties frozen R31 and gains only 6 over R13; p=.637. Deterministic R33 then reverses frozen R31/R13", "status": "DEAD"},
                    {"label": "all-data identity scaling", "note": "685 records lower held-out KL but score 970/1120, below both 384-record and frozen-R31 identity", "status": "DEAD"},
                    {"label": "IW early-prefix versus late-position weighting", "note": "IW ties R13 at pooled n=100; late-within-prefix raises n=30 truncation to .133. Both are closed under the 3k-prefix horizon", "status": "DEAD"},
                    {"label": "FiRe-style confidence filtering", "note": "n=30 .933 shrinks to pooled n=100 .860, exactly R13; mean confidence on early prefixes does not select long-horizon success", "status": "DEAD"},
                    {"label": "outcome-routed teacher rescue", "note": "56 verifier-correct teacher rescues exist, but supervising only their first 3072 tokens yields .900 at n=30 and no promotion", "status": "DEAD"},
                    {"label": "second identity-policy iteration", "note": "R31 sampled rollouts regress .641→.536 accuracy and .369→.476 truncation; refresh compounds rollout/deployment mismatch", "status": "DEAD"},
                    {"label": "greedy invocation determinism audit", "note": "PROMOTED INTO ROUND 33: same-seed default, single-process, eager and serialized runs isolate seed/schedule/kernel drift", "status": "ADOPTED"},
                    {"label": "deployment-matched late-trajectory outcome credit", "note": "OPEN AFTER R33 AUDIT: one-pair train splits and 8k prefix cropping did not test actual long-tail preference learning", "status": "OPEN"},
                ],
            },
            {
                "label": "Round 33: deterministic outcome-preference repair",
                "note": "COMPLETE 89/89 in 14h06m. Measurement improves; model frontier does not. R13 493/560 beats selected unlikelihood 485, and 29/60 beats 25 at 65k",
                "status": "ADOPTED",
                "children": [
                    {"label": "same-seed vLLM replay isolation", "note": "ADOPT MP-OFF NON-EAGER: 100/100 exact versus default 0/100 with 18 flips. Eager only 15/30 exact; serial exact but slow. Greedy seed repeats are not independent", "status": "ADOPTED"},
                    {"label": "verified chosen/rejected trajectory population", "note": "652/685 correct leaves 33 negatives; second deterministic rollout duplicates every response. Fifteen loops, fifteen finished wrong, three searches; no negative diversity", "status": "DEAD"},
                    {"label": "one-epoch gold SFT", "note": "637 train / 48 validation anchors, 80 steps; n100 .860 vs R13 .900 with longer responses. Exact recipe rejected", "status": "DEAD"},
                    {"label": "reference-free SimPO causal chain", "note": "INVALID METHOD-LEVEL NEGATIVE: 48-ID validation request holds out 32/33 pairs, leaving one training pair per arm; distinct seeds confound objectives. True loop tails are cropped away", "status": "OPEN"},
                    {"label": "corrected preference / OXA / Recover-LoRA / TrajFusion lane", "note": "QUEUED AFTER CAPACITY: larger disjoint stochastic edge pool, shared <=20% held-out IDs, correct-base trust region, actual final-window supervision; no new training/data in R34", "status": "OPEN"},
                ],
            },
            {
                "label": "Round 34: resolved-checkpoint precision reinvestment",
                "note": "GPU WORK COMPLETE; CPU FINALIZATION PENDING: all eight fit. mlp4_v24k 507/560 vs R13 493/560; hard65 34/60 vs 29/60. Expanded-budget candidate, paired p=.0649/.2668, no independent confirmation or submission freeze",
                "status": "ADOPTED",
                "children": [
                    {"label": "attn10 / attn11", "note": "Exact recipes rejected: physically fit at 1.716/1.754 GB but gate 87/86 vs R13 90; no n560 promotion. Previously untested R14 size-rejection premise now has generation evidence", "status": "DEAD"},
                    {"label": "embed16", "note": "1,674,624,761 bytes fits even historical B; gate 88/100 vs R13 90. Exact BF16 retained-row upgrade rejected, not all embedding-precision ideas", "status": "DEAD"},
                    {"label": "mlp4_v24k", "note": "CANDIDATE: 1,776,135,539 bytes; 507/560, +14 answers; 34/60 hard, +5; trunc29->16, tokens -13.61%. Changes MLP/embedding/vocab jointly; exceeds old ceiling by93.74MB. Confirm independently before adoption as submission", "status": "ADOPTED"},
                    {"label": "mix64_activation / mix64_fisher", "note": "501/560 and 500/560 vs R13 493, but lose to uniform-MLP4 candidate507. Moment-Fisher not superior; reject exact maps as winners, not faithful ScaleBITS. No identical selector sweep", "status": "DEAD"},
                    {"label": "mix72_fisher / mix64_fisher_a9", "note": "More W4:493/560 ties R13, finished-wrong50 vs38 despite fewer loops; adding W9:gate89/100, not promoted. Exact depth recipes rejected", "status": "DEAD"},
                    {"label": "fixed MLP4 vocabulary / embedding attribution", "note": "R35 COMPLETE: v24/W8 exactly ties R34 507/560; v30/W4=505 and v30/W8=503. More vocabulary or embedding precision is not the missing mechanism on this fixed body", "status": "DEAD"},
                ],
            },
            {
                "label": "Round 35: paired-state frontier",
                "note": "COMPLETE, NO FRONTIER: R34 replays 507/560. AutoRound-200 reaches 510 but reverses by -1/280 confirmation and -4/60 hard65. R34 remains retained",
                "status": "DEAD",
                "children": [
                    {"label": "official AutoRound RTN vs 200-step learned rounding", "note": "Learned rounding beats RTN by 12/560 and is the healthiest challenger, but its +3 vs R34 selection result becomes -1 confirmation/-4 hard65. Canonical method retained as R36 crossover parent, not promoted alone", "status": "DEAD"},
                    {"label": "input-weighted local residual regression", "note": "487/560, net -10 vs R34. The exact rank16 local fit is rejected", "status": "DEAD"},
                    {"label": "paired-state accumulated-error regression", "note": "486/560 (.8679), net -21, p=.00646. More than 3.16B restored weights move; local state reconstruction significantly harms generation", "status": "DEAD"},
                    {"label": "true-tail / protected-correct-state residuals", "note": "Tail is 482/560, net -25, p=.00102; guard is 496/560. Only 9/384 rollouts fail, so protection is underpowered, but broad independent residual correction is closed", "status": "DEAD"},
                    {"label": "VQRound / ReRound faithful implementations", "note": "RESEARCHED OPEN: VQ-parameterized rounding and conditional-diffusion prior are not old weight-VQ cold starts or random threshold noise. Defer until a faithful, budgeted port; not exhausted", "status": "OPEN"},
                ],
            },
            {
                "label": "Round 36: policy-matched architecture crossover",
                "note": "COMPLETE, NO FRONTIER: x_early gains 2 paired reused-set answers but loses 20 on fresh RIMO (p=.01193) and 5 on historical contest63. R34 remains retained",
                "status": "DEAD",
                "children": [
                    {"label": "early-depth quantizer expert graft", "note": "REJECTED: 493/560 neutral T1 vs R34 491, then 129/335 fresh RIMO vs 149. Truncation rises 152->181 while accuracy conditional on finishing rises slightly; the failure is trajectory termination", "status": "DEAD"},
                    {"label": "MLP-only and local-selector grafts", "note": "MLP-only is worst under all reused-set policies. Full-attention, activation-best, layer-best and Viterbi selectors serialize as parent duplicates; local error cannot select a distinct expert path", "status": "DEAD"},
                    {"label": "GDN-only neutral-T1 graft", "note": "R38 FRESH CONFIRMATION: Omni 138/135 vs R34 120/117 out of300, +18 both seeds; neutral main504 vs486. Qwen main511 vs517 retains policy trade-off. R37 exposed RIMO/contest also improved. Use x_gdn as neutral-T1 reference, not a new quantizer or universal dominance", "status": "ADOPTED"},
                    {"label": "TA-policy and hard-benchmark reset", "note": "ADOPTED: T=1/32k evaluation and post-nomination RIMO expose a false reused-set winner. Qwen knobs materially halve truncation, so undisclosed top-p/top-k/penalties remain experimental variables", "status": "ADOPTED"},
                ],
            },
            {
                "label": "Round 37 revision 2: full-prefix HART-Q checkpoint",
                "note": "COMPLETE 109/109: x_gdn improves hard math in both seeds but fails secondary-policy safety; recovery nominee loses 23/12 RIMO answers. Nine failed training IDs make HART underpowered. No automatic checkpoint or submission",
                "status": "ADOPTED",
                "children": [
                    {"label": "exact codec bake-off", "note": "LZMA9 saves 3,983,791 bytes, only 0.224%, below 20MB threshold. No promotion or accuracy effect; stop generic codec sweeps on these symbols", "status": "DEAD"},
                    {"label": "on-policy full-prefix KD control", "note": "All-module KD hard-dev33 vs R34 42; GDN KD40. No hard-dev gain despite ~1.5-1.7% validation improvement and nonzero BF16 updates. Exact 384-problem/32-step recipe not worth repeating", "status": "DEAD"},
                    {"label": "downstream-boundary and GDN-state ladder", "note": "Hidden hard-dev37; readout42 ties R34 then loses 23/12 RIMO answers with increased truncation. Reject this recovery recipe, not faithful direct-code lookahead or full recurrent-state learning", "status": "DEAD"},
                    {"label": "HART-Q v0 revised", "note": "UNDERPOWERED: train9 loops/247 anchors; validation6 loops from4 IDs/58 anchors. HART hard-dev39/37 vs42; GDN main491/514 vs480/520. No frontier. Reopen only with diverse verified failure-prefix repairs, not rank/weight sweeps", "status": "OPEN"},
                    {"label": "hard-first replicated checkpoint promotion", "note": "Audits reveal x_gdn RIMO+9.15pp/contest+7.94pp, both positive clustered intervals. Formal nominee gdn_state fails; x_gdn misses Qwen safety by2 answers. Preserve rule outcome plus policy-conditional gain separately", "status": "ADOPTED"},
                ],
            },
            {
                "label": "Round 38: same-teacher verified failure-prefix repair",
                "note": "R38 UNDERPOWERED, NOT TRAINED:204 failures yield36 matched pairs;20 would train. Failure review finds verifier false negatives as well as real math errors; quantify teacher rejection before scaling. R39 retries later cuts and removes the anchor cap, preserving original scoring and explicit adequacy limits",
                "status": "OPEN",
            },
            {"label": "Round 41 larger failure population within TA20%", "note": "R41 COMPLETE:506 hard train/67val, uniform visits286 and balanced506 hard IDs. Both fit1721.32MB and reduce validation24%, but main492/498 vs Week5 parent505; audit differences inconclusive. Close exact treatment as promotion, not all B recovery. x_gdn512 main but1796.86MB and R341770.64MB are TA20%-rejected after lossless packing; need measured budgeted derivatives", "status": "OPEN"},
            {"label": "Accepted end-to-end precision exchange (R43)", "note": "MEASURED: KL70/96 swaps,24 net changed matrices; CE69/96,30 net. Both1716.3MB, no rollback. KL main510/GSM85.875 vs whole501/84.625 and Week5 503/85.375; all fresh gain intervals cross zero. CE501/84.5 despite9.3% validation reduction. Retain KL alternative, no global promotion. Collector zero-symbol counter was A-only, not a B no-op. Research paused for midsemester", "status": "OPEN"},
            {"label": "Measured x_gdn row-tile derivatives (R42)", "note": "COMPLETE: all3 fit TA20%. Whole1716.31MB/main515 vs Week5 507, but DeepMath audit81.25 vs83.98 and dev97 vs108; paired main p=.185, no global promotion. Tile-weight508/82.23%, activation499/80.86%. Whole cuts36MLPs (26up/10gate), no GDN/down/attention/embedding changes. Retain eligible challengers; no evidence finer tiles or diagonal activation proxy wins. Confirm on clean holdout, not another identical allocation sweep", "status": "OPEN"},
            {"label": "Round 39 complete-solution versus later-prefix repair", "note": "MEASURED: full-solution rank8 fits1,857,143,781B; numeric audit +6/+8 but main -5 and Qwen -4 vs x_gdn, all inconclusive. Retain mixed trial, not B reserve. Repair UNTRAINED:20 complete matched pairs; full training16 hard+512 anchors.260/374 verified attempts rejected by length/label filter. Separate full-only/repair-only/matched data before more retries; no claim adequately populated repair exhausted", "status": "OPEN"},
            {"label": "Round 40 independent failure populations and hard-balanced learning", "note": "MEASURED UNDERPOWERED:27 full/28 repair hard train IDs;4/6 hard-val. Uniform only10/216 hard updates;50%-hard oversampling does not add diversity. Fresh DeepMath mean uniform75.50%, balanced72.00%, x_gdn76.67%; paired deltas -1.17pp inconclusive and -4.67pp CI[-7.83,-1.50]. Keep x_gdn reserve. New B packages1,857,143,781B are TA20%-unchecked; historical budget only. Reopen with genuinely larger useful population, not a sampler/rank sweep", "status": "OPEN"},
        ],
    },
    "A": {
        "label": "BUCKET A — TA10% conservative 864MB — hidden8 selected for Week08",
        "note": "R43 retained hidden8 main230/560,GSM30%,formal82/128 vs CE217/23.375%/64. Fresh50-family gain+6.625pp CI[2.625,10.875] supports existing hidden candidate, not new algorithm claim. Most errors finish but break arithmetic/conditions; BF16 GSM92.875% rules out saturation. New R43 arms regress. Official Week5 A0 remains unexplained; Week08 hidden8 official-script verification reported successful, not a new TA score",
        "status": "OPEN",
        "children": [
            {"label": "Round 41 physical solution transfer", "note": "R41 COMPLETE: exact JSON confirms all A packages847.37–847.70MB fit864MB. Hidden8 main231 vs R40 CE232/560; audit55.75 vs55%, CI[-4,+5.5]pp. CE16 main211. Plain diverse KD legacy36.67 vs CE38.83/parent22.17 revises attribution. Relational34% dev not nominated. Raw CE failures272 finished wrong/56 budget: premise binding and arithmetic errors. No frontier; BF16 audit93.5% rules out A saturation", "status": "OPEN"},
            {"label": "Accepted native sparse code updates (R43)", "note": "EXACT RECIPE REJECTED: all-code pilot21/128 stops; MLP continuation stops288, selected pilot main113/560,GSM9.25%; GDN selected pilot169/13.25%. Bounded centers validation-10.4% yet main184 vs parent217,GSM21 vs23.375%. Real accepted edits fail free-generation transfer; 4-probe transactions overfit/forget despite local acceptance. No STE/no-op explanation, no claim all discrete learning exhausted. Preserve packages, pause for midsemester", "status": "DEAD"},
            {"label": "Verified constraints x movable codes (R42)", "note": "COMPLETE: fixed+constraint main222 ties parent, fresh DeepMath36.13 vs41.21%, formal67 vs73/128. Better than fixed210/32.23%, not parent. Both movable arms1/560, validation~.59->2.1 and real3.74–3.84% code changes per parameter-visit. Exact long constant-LR recipe rejected, not all discrete learning. Contrast gap improves but composition/arithmetic fails. Numeric audit has yes/no label mismatch; preserve frozen scores. Next requires changed bounded updates/data semantics and early collapse gates, not identical repetitions", "status": "OPEN"},
            {"label": "Round 38 hybrid-group actual-weight/centroid QAT", "note": "MEASURED FEASIBILITY: direct local1/24, global2/24 then13/100 and29/300;900750531 bytes. All group repacks exact. Progressive final0/24;2bit bridge23/100 but145MB over A. No causal global-KL claim from tiny screen; retain direct and test changed long-prefix/completion objective, not another cold codec", "status": "OPEN"},
            {"label": "Round 39 horizon/termination plus charged GDN capacity", "note": "MEASURED: longKD900,750,143B provisional numeric-audit reference67/68 vs parent50/47 out of300, net+17/+21 (paired p=.004551/.000753). Same300 questions across seeds; not comparable to R38 broad Omni9.67%. Gate24 vs12, dev7 vs9. ShortKD gate19/dev11; CE20/14; residual19/13 with18.48MB extra payload. Response review: clustered gain CI+3.50 to+9.33pp, wrong finished37->72, constraint/counterexample failures. Continued learning works narrowly; horizon alone not isolated, residual rank escalation unsupported, CE trade-off retained", "status": "ADOPTED"},
            {"label": "Round 40 global assignment and representation learning", "note": "MEASURED: eight training arms/49 evaluations complete. A diverse solution-CE129/104 and hidden113/99 vs parent69/64 per300; clustered gain CI[12.33,21.00]/[9.33,17.00]pp. CE trunc62.33->11.33% but wrong-finished incl unparsed98->300 over600 responses. Provisional source-scoped A gain; final TA-sized packages unmeasured, no novelty claim", "status": "ADOPTED", "children": [
                {"label": "Fresh data versus richer supervision attribution", "note": "Plain diverse KD gate20/dev17 narrowly misses nomination; CE18/20 and hidden24/14. Missing same-audit plain-KD control; cannot attribute gain to CE/hidden alone. Audit is now exposed; use independent confirmation and BF16 ceiling", "status": "OPEN"},
                {"label": "Rotating decoded-start masters, one64-step pass per layer", "note": "Gate20/dev13 vs parent26/8; no fresh promotion. Only~0.012% MLP/GDN assignments change by unweighted matrix means; full-attn~0.809%. Close exact weak recipe, not global QAT. Substantially different code updates required to reopen", "status": "DEAD"},
            ]},
            {"label": "4x sharing + 3-bit + 32k vocab = 855 MB", "note": "RETRACTED as the plan: 831 MB was a closed-form error. 855 MB is OUTSIDE the band", "status": "DEAD"},
            {"label": "A1 = m3l3a4e4 + 8x MLP sharing + 32k vocab", "note": "791 MB mathematically fits, but both raw sharing and low-rank-delta sharing scored zero; this untrained route is closed", "status": "DEAD"},
            {"key": "w16_sh2_mean_rp12", "label": "raw sharing damage — independently isolated at BF16", "note": "ROUND 8: 2x mean, 2x first, and 4x mean all 0.000 before quantization. Recovery training is the whole problem", "status": "DEAD"},
            {
                "key": "r10_a_delta_f2_r64_n30",
                "label": "Round 10: shared anchor + low-rank per-layer deltas",
                "note": "factor 2/rank 64 is 0/30 despite 43% finishing; raw layer differences are not low-rank enough",
                "status": "DEAD",
                "children": [
                    {"key": "r10_a_delta_f8_r64_n30", "label": "factor 8/rank 64", "note": "100% truncation, 0/30", "status": "DEAD"},
                    {"key": "r10_a_delta_f8_r32_n30", "label": "factor 8/rank 32", "note": "100% truncation, 0/30", "status": "DEAD"},
                    {"key": "r10_a_delta_f8_r16_n30", "label": "factor 8/rank 16", "note": "100% truncation, 0/30; size-relevant endpoint closed", "status": "DEAD"},
                ],
            },
            {
                "label": "Round 11: extensive extreme-low-bit cold-start funnel",
                "note": "12/12 stopped at n=12; every A row 0 accuracy / 0 parse. Uncharged input rows made the screens generous, not pessimistic",
                "status": "DEAD",
                "children": [
                    {"key": "r11_control_gptq_mlp2_n12", "label": "calibrated MLP@2 and full-body@2 controls", "note": "both 0/12; calibrated two-bit weights are not a coherent cold start", "status": "DEAD"},
                    {"key": "r11_a_ternary_uniform_n12", "label": "ternary / binary+sparse residual", "note": "all five scalar/sparse allocations 0/12 and zero parse", "status": "DEAD"},
                    {"key": "r11_a_vq15_uniform_n12", "label": "residual vector codebooks", "note": "all five 0/12 and zero parse; vq15 finishes 11/12, proving the failure is reasoning", "status": "DEAD"},
                    {"label": "pinned GSQ source audit", "note": "PASS at 03fc16484c36; training can be integrated without replacing the environment", "status": "ADOPTED"},
                ],
            },
            {"label": "Round 12: charged post-projection recovery adapters", "note": "all three recovery rows are 0/12, zero parse and 100% truncation; ordinary MLP-LoRA recovery is closed", "status": "DEAD"},
            {"label": "Round 12: Hadamard coefficient-codec kill gates", "note": "all four A transform rows are 0/12 with zero parse; rejected", "status": "DEAD"},
            {"label": "Round 18 transfer gate: teacher-distribution training", "note": "CLOSED FOR THE TESTED A CONTROL: Round 25's learned two-bit representative worsened MSE by 250.38% (NMSE 1.2062), so it cannot expand to global A training", "status": "DEAD"},
            {
                "label": "Historical R24–26 sub-2-bit portability proxy ladder",
                "note": "CLOSED FOR THESE RECIPES: proxies miss size/local gates or collapse in generation. This is not a universal negative for their cited upstream algorithms; canonical reconstruction/training remains a separate test",
                "status": "DEAD",
                "children": [
                    {"label": "Round 24 A0: TWLA-inspired asymmetric-ternary proxy", "note": "only 5.23% local gain and 919.5 MB projected size; proxy rejected, not the complete upstream weight pipeline", "status": "DEAD"},
                    {"label": "Round 24 A1: NanoQuant-inspired binary ADMM proxy", "note": "39.12% local gain and valid projected size, then 0/12 with 100% truncation; bounded training-free proxy failed, not the full published reconstruction pipeline", "status": "DEAD"},
                    {"label": "A2: learned ButterflyQuant front-end", "note": "Round 26 physical uniform/activation artifacts are 812.909 MB; both score 0/12, zero parse and full truncation despite a 42.85% held-out bridge gain", "status": "DEAD"},
                    {"label": "A2b: succinct binary plus sparse-residual artifact", "note": "Round 26 physical magnitude/activation artifacts are 814.473/824.221 MB; both score 0/12, zero parse and full truncation despite a 68.95% bridge gain", "status": "DEAD"},
                    {"label": "A3: LittleBit-2 Joint-ITQ QAT", "note": "Round 25 FAILED: 14.95% gain misses the 25% gate and absolute NMSE remains .6126", "status": "DEAD"},
                    {"label": "Round 24 A4: recurrence-aware grouped ternary proxy", "note": "67.72% recurrence gain but 919.5 MB projected size; physically invalid for A", "status": "DEAD"},
                    {"label": "Round 25: learned two-bit representative control", "note": "FAILED: MSE worsened 250.38% and NMSE reached 1.2062; this A expansion gate is closed", "status": "DEAD"},
                ],
            },
            {"label": "Canonical low-bit representation coverage beyond R48", "note": "R51 BUILT: upstream AQLM residual k-means/full-XTX beam at A1.5body bpw, dense codebook CE and actual global PV optimizer with full200-matrix gradients/code updates. All32-layer block-QAT1/4-layer windows. Unmeasured. VPTQ/full NanoQuant/weight-only TWLA remain open; old proxies are not family-level negatives", "status": "OPEN"},
            {"label": "Round 13: AW/sigma-delta/SRR portfolio", "note": "all five arms failed the n=12 coherence gate", "status": "DEAD"},
            {"label": "trained sharing fallback", "note": "CLOSED as a standalone premise after Round 8 raw sharing, Round 10 trained low-rank deltas, Round 24 aligned prediction, and Round 25 depth-Haar (34.94% coarse energy) all failed", "status": "DEAD"},
            {"label": "loop-aware calibration", "note": "CONDITIONAL RULE, not an independent candidate: it becomes mandatory only if a tied representation survives; no sharing candidate remains to calibrate", "status": "DEAD"},
            {"label": "marker-penalty baked into the weights", "note": "CLOSED: it is a model-baked decoding heuristic, while repeated penalty sweeps, learned brevity, boundary weighting, EOS Fisher and final-answer Fisher already test the termination premise more directly", "status": "DEAD"},
            {"label": "structural depth pruning", "note": "DISQUALIFIED: GSM8K 79.3 -> 0.9 at 25% removal; AIME24 collapses after ONE layer", "status": "DEAD"},
            {"label": "Round 7 decision: defer sub-2-bit PTQ", "note": "RETRACTED after all training-free sharing paths failed; the new controlled extreme-low-bit screen above supersedes it", "status": "DEAD"},
            {"label": "progressive B→A precision homotopy", "note": "R38 exact schedule fails24-question final screen;2bit bridge23/100 is not A. Centers reinitialize at level changes and progressive gets1 final-rate sweep vs direct3. Reopen only with transported codebooks/equal final-rate adaptation or changed long-horizon signal; no blanket closure of progressive QAT", "status": "OPEN"},
        ],
    },
}

SHARED = {
    "label": "SHARED FINDINGS (apply to every bucket)",
    "note": "measured once, reused everywhere",
    "status": "ADOPTED",
    "children": [
        {"label": "accuracy ≈ (1−truncation) × acc|finished — ONLY above ~2 GB", "note": "acc|fin ~1.0 down to 1.89 GB, then falls off a cliff: all3 finishes 34% and gets 0% of them", "status": "ADOPTED"},
        {"label": "below ~2 GB compression breaks REASONING, not termination", "note": "round 7 reversal: rp=1.50 cut all3 truncation 0.98->0.66 and bought exactly 0 accuracy", "status": "ADOPTED"},
        {"label": "decoding cannot rescue a broken model", "note": "3 penalties on all3, truncation monotonically better, accuracy 0.000 every time", "status": "DEAD"},
        {"label": "rp=1.20 is the optimum, and it does NOT move with compression", "note": "RETRACTED 'rises with compression': bf16 re-measured peaks at 1.20 too (0.940 vs 0.900). 1.10 was simply the wrong default", "status": "ADOPTED"},
        {"label": "over-penalising past ~1.2 is expensive", "note": "m3l6a8e8: 0.300 at 1.20, 0.030 at 1.35. all3: rp=1.30 truncates WORSE than rp=1.10", "status": "ADOPTED"},
        {"label": "linear_attn goes to 6 bits free, 5 at −6 pts", "note": "−2.0 GB; the bits every published Qwen3.5 checkpoint strands", "status": "ADOPTED"},
        {"label": "full_attn is the fragile component", "note": "@4 costs 21 pts for 0.44 GB; keep it at 8+", "status": "ADOPTED"},
        {"label": "mlp@5 is the single highest-value bit", "note": "mlp 4→5 is +11 pts for 0.29 GB and lands exactly on bf16. mlp@4 caps at 0.920", "status": "ADOPTED"},
        {"label": "embed bits INTERACT with mlp bits", "note": "embed@4 costs 8 pts at mlp@4 and 0 pts at mlp@5 — a shared error budget, not a per-component cost", "status": "ADOPTED"},
        {"label": "the winning configs emit FEWER tokens than bf16", "note": "10336 / 10838 vs 11128. Light quantization + rp=1.20 tightens termination rather than breaking it", "status": "ADOPTED"},
        {"label": "group_size 64", "note": "no gain on any config, +0.06 GB — rejected", "status": "DEAD"},
        {"label": "3-bit cliffs were RTN artifacts", "note": "ROUND 8 exact control: m3l3a8e8 0.000 RTN → 0.860 GPTQ", "status": "ADOPTED"},
        {"label": "small gates do not establish a frontier", "note": "Historical invocation drift was large; R33 fixes replay but n100 subset uncertainty remains. Proxy loss is a falsifier, not an across-method selector; use n560 and paired flips", "status": "ADOPTED"},
        {"label": "local proxy improvement is not whole-model evidence", "note": "Rounds 24–26 repeatedly improved activation error, recurrence drift, or cosine and then collapsed in generation; every new representation gets a physical whole-model funnel", "status": "ADOPTED"},
        {"label": "Round-27 default B replay is nondeterministic", "note": "R33 resolves it: VLLM_ENABLE_V1_MULTIPROCESSING=0, non-eager greedy gives exact replay. Do not count seed-only duplicates as extra examples", "status": "ADOPTED"},
        {"label": "Round-34 denominator is explicit, historical accounting is frozen", "note": "HF BF16 weight files=9,319,828,096 bytes; B=floor(20%)=1,863,965,619. Exclude non-weight repo files, report the assumption, and retain prior 1,682,400,000-byte decisions", "status": "ADOPTED"},
        {"label": "method closure requires a meaningful treatment", "note": "R33's four one-pair preference arms and cropped-away loop tails cannot falsify SimPO or unlikelihood; audit train/validation counts and scored regions before launching", "status": "ADOPTED"},
        {"label": "R44 charged deployed-prefix recovery across A/B/C", "note": "MEASURED: A offline-JSD p2 improves220→252/560 and234→282/800 GSM. B offline gains GSM677→709 but loses main517→509 and truncation rises1.07→5.18%; retain parent. C parent525 vs teacher528, nominees523/524; retain R18 tail. All19 packages fit;8k prefix horizon and512 questions limit unconditional distillation. No broad B/C gain", "status": "ADOPTED"},
        {"label": "R45 source and lexical causal tests plus verified witness repair", "note": "MEASURED: B scale50 main503 vs508, GSM694 vs681/800; C uniform6 main525 vs522, GSM753 vs741, contest78 vs74/126. Small paired gains/ranking reversal do not establish dominance. Full embedding swap140 vs142/176 fails; no row repair. B CE144/176 and C witness150/176 tied nominees but were not confirmed. C CE validation best256 then drifts; R46 resolves these gaps. No actual continuation verification in this witness-JSD recipe", "status": "ADOPTED"},
        {"label": "R46 verified continuations versus matched solution CE", "note": "MEASURED: B matched506main/336GSM/76contest vs parent508/342/68; repair504/336/69 does not beat canonical CE. C early removes18contest truncations but main-1/GSM-6; C pairs skipped53<64train. C witness523/374/77 and uniform6525/372/78 remain useful; no robust broad win. Incorrect gold/nonunique construction checks independently found. Sparse repeated63target positions and privileged reference mismatch motivate objective/data reset", "status": "ADOPTED"},
        {"label": "R47 numeric correctness RL versus matched canonical CE", "note": "MEASURED, no broad promotion: B RL main500/GSM326/fresh230 vs508/342/239 parent; C508/350/239 vs525/372/248. CE worse: B442/300/219,C465/278/195. All12 packages fit/change weights;18432 rollouts yield310B/125C mixed groups. Real dropped quantities/units and checker artifact independently inspected. Reject these narrow frozen-base recipes, not RL as a field", "status": "DEAD"},
        {"label": "R48 canonical-compressor and learned-source mega suite", "note": "MEASURED33configs+3controls: QTIP B516main/370GSM/989fresh vs tile507/343/949, contest69vs71. C HQQ6 main527/fresh995 vs uniform6515/995, QTIP GSM383/fresh990; no dominant C. All new A0, every package fits. Untuned canonical representation beats old B optimization. Wasteful zero-A confirmation closed; cold proxy failure never means algorithm-wide exhaustion", "status": "ADOPTED"},
        {"label": "R49 precision reinvestment and fixed-code channel recovery", "note": "MEASURED16arms: B QTIP out4 511main/377GSM/76contest/990fresh vs parent516/370/69/984. Six contest gains AIME, one HMMT. Complementary C winners; all4new A0/32. B CE selected step0 so learning was not generation-tested. Not full QTIP tuning or broad statistically established frontier", "status": "ADOPTED"},
        {"label": "R50 stronger-teacher and long-prefix distillation", "note": "MEASURED: all16 exports fit, all8 trajectories regress. B8k main199/fresh54 vs parent511/242, paired fresh188lost/0gained; B30k180/49. A77/26 vs243/87; C177/52 vs527/241. 9B teacher34/63 vs adapted4B43/63. Actual29949-token prefixes but at most98304 direct labels, short canonical anchors and unconstrained corrections. Reject exact recipe, not all distillation/long-context learning. Tiny parity passes; full4B runtime mismatch not ruled out. Retain parents; early generation and changed dense hard supervision needed", "status": "DEAD"},
        {"label": "R51 dense contest learning and representation expansion", "note": "BUILT UNMEASURED20trajectories/up to60exports+6starts=66new candidates. R1/QwQ1536unique demonstrations; sparse64/dense labels,8k/30k,protected A,learned B LUT; matched parent-KL dense arms; native initialization probe and32-step HMMT futility screen. Existing128/384 schedules and AQLM work preserved. Author AQLM/global PV and all32-layer1/4-window block-QAT remain. HMMT63 nominates;3seeds/Nov30/hard128 confirmation. Not paper-identical HYB/YAQA, all-method exhaustion or guaranteed frontier", "status": "BUILT"},
    ],
}

MARK = {"ADOPTED": "[+]", "BUILT": "[~]", "DEAD": "[x]", "OPEN": "[ ]"}


def load_metrics() -> dict[str, dict]:
    from eaimath import ledger

    return {r["checkpoint"]: r for r in ledger.load()}


def render(node: dict, metrics: dict, prefix: str = "", is_last: bool = True,
           is_root: bool = False) -> list[str]:
    connector = "" if is_root else ("`-- " if is_last else "|-- ")
    row = metrics.get(node.get("key", ""))
    if row and row.get("accuracy") is not None:
        size = "" if row.get("size_gb") is None else f"  {row['size_gb']:>5.2f} GB"
        stats = f"{size}  acc {row['accuracy']:.3f}  trunc {row['truncation_rate']:.2f}"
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
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    metrics = load_metrics()
    sections = [("Historical R1–7 search (original policy and budget)", TREE), ("Shared findings (read dated scope)", SHARED)]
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
        "What we tried, why, and what it settled. `docs/generated/RESULTS.md` has the scores;\n"
        "this has the *shape of the search*, so dead ends stay visible.\n\n"
        "Auto-generated by `scripts/render_tree.py` — topology is declared there,\n"
        "numbers come from the per-checkpoint records in `experiments/records/`.\n\n"
        "`[+]` on the path forward &nbsp; `[x]` measured and rejected &nbsp; "
        "`[~]` built, not run &nbsp; `[ ]` queued\n\n"
        "Nodes marked RETRACTED are conclusions a later round overturned. They stay\n"
        "in the tree on purpose; later evidence can overturn earlier interpretations.\n"
        "R48 reviewed: QTIP advances B main/GSM/fresh, not contest; C has complementary winners.\n"
        "R49 reviewed: out4 is a B challenger, mostly AIME not HMMT gain; A retains R44.\n"
        "R50 reviewed: all learned trajectories regress; retain parents. R51 A/B suite built, unmeasured.\n"
        "Current TA-size eligibility is separate from historical bucket labels.\n\n"
        + body + "\n\n"
        "## Current evaluation and accounting contract\n\n"
        "- Current research uses single-process non-eager vLLM, thinking,\n"
        "  R41–51 evaluation: full-vocabulary BF16, T1/p.95/k20/pp1.5/rp1 and32,000 tokens.\n"
        "  R51 selects on explicit HMMT63, with separate Nov30/hard128 confirmation.\n"
        "  Earlier32,768-token masked neutral/Qwen policies are historical.\n"
        "  Greedy/rp1.20 and65k results are historical diagnostics, not matched controls.\n"
        "  Repeated stochastic seeds share questions; do not treat them as new problems.\n"
        "- Round 34 explicitly uses the 9,319,828,096-byte official BF16\n"
        "  weight-file denominator, not the 9,342,907,469-byte all-file total.\n"
        "  Its 20% ceiling is 1,863,965,619 bytes; historical ceilings are frozen.\n"
        "  This is the documented checkpoint interpretation, not a claim of\n"
        "  official acceptance before evaluation.\n"
        "- The base remains strictly Qwen3.5-4B. A different smaller model is\n"
        "  not an authorized substitute. Output budgets are per generation.\n"
        "- TA runtime and decoding overrides remain external uncertainties;\n"
        "  every submission must expose its defaults and exact artifact bytes.\n"
        "- Week5 supersedes old research size eligibility: conservative complete-file\n"
        "  caps A864,000,000/B1,728,000,000 bytes; actual TA size_frac classifies.\n"
        "  Only explicitly verified packages are certified. Research vocabulary\n"
        "  masking/32,768-token history differs from current full-vocabulary runs.\n"
    )
    print(f"wrote {OUTPUT}")
    print(body)


if __name__ == "__main__":
    main()
