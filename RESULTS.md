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


```
bucket  band              size range   bits/weight   aim for
------------------------------------------------------------
A       ≤10%            0.00–0.84 GB     0.00–1.60     0.82 GB
B       10–20%          0.84–1.68 GB     1.60–3.20     1.65 GB
C       20–40%          1.68–3.36 GB     3.20–6.40     3.30 GB

Scored on accuracy within a band, so aim at the ceiling — being smaller earns nothing.
Denominator: 8.412 GB (text-only). If graders use the full repo (9.313 GB) every limit is ~11% looser.
```

### Bucket A — ≤10% (0.00–0.84 GB)

**No viable candidate yet.**


### Bucket B — 10–20% (0.84–1.68 GB)

**Current best: 0.000** — `all3` at 1.65 GB. Ceiling is 1.68 GB; there is no reward for coming in under it.

| checkpoint | % | size GB | bpw | acc | trunc | mean tok | notes |
|:--|--:|--:|--:|--:|--:|--:|:--|
| all3 | 19.6 | 1.65 | 3.14 | 0.000 | 0.980 | 32120 | collapsed |

### Bucket C — 20–40% (1.68–3.36 GB)

**Current best: 0.920** — `m4l6a8e8_rp12` at 2.89 GB. Ceiling is 3.36 GB; there is no reward for coming in under it.

| checkpoint | % | size GB | bpw | acc | trunc | mean tok | notes |
|:--|--:|--:|--:|--:|--:|--:|:--|
| m4l6a8e8_rp12 | 34.4 | 2.89 | 5.50 | 0.920 | 0.070 | 12251 | — |
| m4l8a8e8_g64 | 38.1 | 3.21 | 6.10 | 0.900 | 0.080 | 12752 | g=64 flat (+0.010) for +0.07 GB — finer groups rejected |
| m4l8a8e4_rp12 | 33.6 | 2.83 | 5.38 | 0.900 | 0.100 | 12921 | **BEST**: 2.83 GB at w16 accuracy. rp=1.20 not 1.10 — zero bytes |
| m4l8a8e8 | 37.4 | 3.14 | 5.98 | 0.890 | 0.110 | 13706 | **best accuracy** — 3.14 GB at 0.890, i.e. w16 within noise |
| m4l8a16e4 | 37.0 | 3.12 | 5.93 | 0.880 | 0.110 | 13990 | linear_attn@8 free AGAIN (+0.010) for −1.00 GB |
| m4l6a8e4_g64 | 31.4 | 2.64 | 5.02 | 0.870 | 0.130 | 15043 | linear_attn@6; promising at 2.64 GB, worth a g=128 + rp=1.20 rerun |
| m4l5a8e4_rp12 | 29.1 | 2.45 | 4.66 | 0.860 | 0.130 | 13712 | — |
| m4l6a8e4_rp12 | 30.6 | 2.57 | 4.90 | 0.840 | 0.150 | 13894 | — |
| m4l8a8e4 | 33.6 | 2.83 | 5.38 | 0.820 | 0.190 | 14790 | **best size at usable accuracy**; acc|finished 0.988, loss is all truncation |
| m4l8a16e4_g64 | 37.8 | 3.18 | 6.04 | 0.800 | 0.220 | 16174 | g=64 does not help (−0.080) |
| m4l8a8e4_g64 | 34.4 | 2.89 | 5.50 | 0.790 | 0.200 | 15988 | g=64 does not help (−0.030) and costs +0.06 GB |
| m4l4a8e4_rp12 | 27.6 | 2.32 | 4.42 | 0.750 | 0.270 | 17637 | — |
| all4_lin8 | 31.9 | 2.68 | 5.10 | 0.690 | 0.340 | 18496 | embed@4 free (−3 pts = noise) for 0.94 GB |
| m4l4a8e4 | 27.6 | 2.32 | 4.42 | 0.670 | 0.410 | 19976 | GDN cliff confirmed between 8 and 4 bits |
| mlp4_lin4 | 37.1 | 3.12 | 5.93 | 0.460 | 0.600 | 23347 | linear_attn@4 = cliff |
| all4 | 25.9 | 2.18 | 4.14 | 0.380 | 0.670 | 25224 | acc|finished still 1.000 — the loss is pure truncation |
| m3l8a8e4 | 30.2 | 2.54 | 4.84 | 0.220 | 0.850 | 28558 | MLP cliff confirmed between 4 and 3 bits |
| mlp3_lin8 | 28.5 | 2.40 | 4.56 | 0.110 | 0.940 | 31033 | mlp@3 = cliff |
| mlp3_lin4 | 22.5 | 1.89 | 3.60 | 0.050 | 0.980 | 32224 | 98% truncated, yet acc|finished still 1.000 |
| mlp2_lin8 | 25.1 | 2.11 | 4.02 | 0.000 | 0.000 | 1023 | distinct failure: gibberish, stops at 1k tokens, 0% parse |

### Too large to submit (>40%) — reference points only

| checkpoint | % | size GB | bpw | acc | trunc | mean tok | notes |
|:--|--:|--:|--:|--:|--:|--:|:--|
| mlp4_lin8 | 43.0 | 3.62 | 6.89 | 0.720 | 0.290 | 17105 | linear_attn@8 free on top of attn@4 — GDN survives INT8 |
| m4l16a16e4 | 48.8 | 4.11 | 7.81 | 0.870 | 0.120 | 13724 | embed@4 free; GDN and attention untouched |
| mlp4_attn4 | 54.8 | 4.61 | 8.78 | 0.690 | 0.300 | 17938 | full_attn@4 costs 21 pts for 0.44 GB — worst trade found |
| mlp4 | 60.0 | 5.05 | 9.60 | 0.900 | 0.100 | 13098 | Red Hat's recipe (GDN untouched). No loss vs w16. |
| bf16 | 100.0 | 8.41 | 16.00 | 0.950 | 0.050 | 11128 | reference; greedy + repetition_penalty=1.10 |
| bf16-greedy-nopenalty | 100.0 | 8.41 | 16.00 | 0.620 | 0.460 | 20353 | same weights, no penalty — decoding alone cost 33 pts |
| w16 | 100.0 | 8.41 | 16.00 | 0.900 | 0.070 | 10974 | identity check: quantize/save/eval path is lossless |

