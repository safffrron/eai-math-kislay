# Results ledger

One row per **checkpoint**. Sweeps and ablations live in `experiments/`; this is
only the milestone numbers.

Auto-generated. `experiments/ledger.json` is written by whichever machine runs
the sweep — **never hand-edit it**, or it will conflict on the next pull.
Commentary is curated in `CURATED_NOTES` in `src/eaimath/ledger.py`.

Eval protocol: `gate` (MATH-500 levels 4-5, n=100), 32,768-token cap, greedy with
`repetition_penalty=1.10`. Size is the **analytic** compressed size from the
quantization recipe, not bytes on disk (the restored checkpoint is always bf16).

Noise floor is ~±5 points unpaired; use `scripts/05_compare_runs.py` for paired
McNemar before believing a small delta.


| checkpoint | size GB | bpw | acc | trunc | mean tok | notes |
|:--|--:|--:|--:|--:|--:|:--|
| bf16 | 8.41 | 16.00 | 0.950 | 0.050 | 11128 | reference; greedy + repetition_penalty=1.10 |
| bf16-greedy-nopenalty | 8.41 | 16.00 | 0.620 | 0.460 | 20353 | same weights, no penalty — decoding alone cost 33 pts |
| w16 | 8.41 | 16.00 | 0.900 | 0.070 | 10974 | identity check: quantize/save/eval path is lossless |
| mlp4 | 5.05 | 9.60 | 0.900 | 0.100 | 13098 | Red Hat's recipe (GDN untouched). No loss vs w16. |
| mlp4_attn4 | 4.61 | 8.78 | 0.690 | 0.300 | 17938 | full_attn@4 costs 21 pts for 0.44 GB — worst trade found |
| m4l16a16e4 | 4.11 | 7.81 | 0.870 | 0.120 | 13724 | embed@4 free; GDN and attention untouched |
| mlp4_lin8 | 3.62 | 6.89 | 0.720 | 0.290 | 17105 | linear_attn@8 free on top of attn@4 — GDN survives INT8 |
| m4l8a8e8_g64 | 3.21 | 6.10 | 0.900 | 0.080 | 12752 | g=64 flat (+0.010) for +0.07 GB — finer groups rejected |
| m4l8a16e4_g64 | 3.18 | 6.04 | 0.800 | 0.220 | 16174 | g=64 does not help (−0.080) |
| m4l8a8e8 | 3.14 | 5.98 | 0.890 | 0.110 | 13706 | **best accuracy** — 3.14 GB at 0.890, i.e. w16 within noise |
| mlp4_lin4 | 3.12 | 5.93 | 0.460 | 0.600 | 23347 | linear_attn@4 = cliff |
| m4l8a16e4 | 3.12 | 5.93 | 0.880 | 0.110 | 13990 | linear_attn@8 free AGAIN (+0.010) for −1.00 GB |
| m4l8a8e4_g64 | 2.89 | 5.50 | 0.790 | 0.200 | 15988 | g=64 does not help (−0.030) and costs +0.06 GB |
| m4l8a8e4 | 2.83 | 5.38 | 0.820 | 0.190 | 14790 | **best size at usable accuracy**; acc|finished 0.988, loss is all truncation |
| m4l8a8e4_rp12 | 2.83 | 5.38 | 0.900 | 0.100 | 12921 | **BEST**: 2.83 GB at w16 accuracy. rp=1.20 not 1.10 — zero bytes |
| all4_lin8 | 2.68 | 5.10 | 0.690 | 0.340 | 18496 | embed@4 free (−3 pts = noise) for 0.94 GB |
| m4l6a8e4_g64 | 2.64 | 5.02 | 0.870 | 0.130 | 15043 | linear_attn@6; promising at 2.64 GB, worth a g=128 + rp=1.20 rerun |
| m3l8a8e4 | 2.54 | 4.84 | 0.220 | 0.850 | 28558 | MLP cliff confirmed between 4 and 3 bits |
| mlp3_lin8 | 2.40 | 4.56 | 0.110 | 0.940 | 31033 | mlp@3 = cliff |
| m4l4a8e4 | 2.32 | 4.42 | 0.670 | 0.410 | 19976 | GDN cliff confirmed between 8 and 4 bits |
| all4 | 2.18 | 4.14 | 0.380 | 0.670 | 25224 | acc|finished still 1.000 — the loss is pure truncation |
| mlp2_lin8 | 2.11 | 4.02 | 0.000 | 0.000 | 1023 | distinct failure: gibberish, stops at 1k tokens, 0% parse |
| mlp3_lin4 | 1.89 | 3.60 | 0.050 | 0.980 | 32224 | 98% truncated, yet acc|finished still 1.000 |
| all3 | 1.65 | 3.14 | 0.000 | 0.980 | 32120 | collapsed |

Baseline for deltas: **bf16 = 0.950 acc, 0.050 trunc, 11128 tokens, 8.41 GB**.
