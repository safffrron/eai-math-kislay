# Results ledger

One row per **checkpoint**. Sweeps and ablations live in `experiments/`; this is
only the milestone numbers.

Auto-generated from `experiments/ledger.json` — edit that, or use
`ledger.record(...)`, rather than editing this file.

Eval protocol: `gate` (MATH-500 levels 4-5, n=100), 32,768-token cap, greedy with
`repetition_penalty=1.10`. Size is the **analytic** compressed size from the
quantization recipe, not bytes on disk (the restored checkpoint is always bf16).

Noise floor is ~±5 points unpaired; use `scripts/05_compare_runs.py` for paired
McNemar before believing a small delta.


| checkpoint | size GB | bpw | acc | trunc | mean tok | notes |
|:--|--:|--:|--:|--:|--:|:--|
| bf16 | 8.41 | 16.00 | 0.950 | 0.050 | 11128 | reference; greedy + repetition_penalty=1.10 |
| bf16-greedy-nopenalty | 8.41 | 16.00 | 0.620 | 0.460 | 20353 | same weights, no repetition penalty -- decoding cost 33 pts |
| w16 | 8.41 | 16.00 | 0.900 | 0.070 | 10974 | identity check: pipeline is lossless (0.900 vs bf16 0.950 = noise) |
| mlp4 | 5.05 | 9.60 | 0.900 | 0.100 | 13098 | RedHat recipe (GDN untouched). No loss vs w16. |
| mlp4_attn4 | 4.61 | 8.78 | 0.690 | 0.300 | 17938 | full_attn@4 costs 21 pts for 0.44 GB -- worst trade |
| mlp4_lin8 | 3.62 | 6.89 | 0.720 | 0.290 | 17105 | linear_attn@8 free on top of attn@4 |
| mlp4_lin4 | 3.12 | 5.93 | 0.460 | 0.600 | 23347 | linear_attn@4 = cliff |
| all4_lin8 | 2.68 | 5.10 | 0.690 | 0.340 | 18496 | embed@4 free (-3 pts = noise) for 0.94 GB |
| mlp3_lin8 | 2.40 | 4.56 | 0.110 | 0.940 | 31033 | mlp@3 = cliff |
| all4 | 2.18 | 4.14 | 0.380 | 0.670 | 25224 | acc|finished still 1.000 -- pure truncation loss |
| mlp2_lin8 | 2.11 | 4.02 | 0.000 | 0.000 | 1023 | different failure: gibberish, stops early, never emits boxed |
| mlp3_lin4 | 1.89 | 3.60 | 0.050 | 0.980 | 32224 | 94% truncated |
| all3 | 1.65 | 3.14 | 0.000 | 0.980 | 32120 | collapsed |

Baseline for deltas: **bf16 = 0.950 acc, 0.050 trunc, 11128 tokens, 8.41 GB**.
