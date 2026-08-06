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

Baseline for deltas: **bf16 = 0.950 acc, 0.050 trunc, 11128 tokens, 8.41 GB**.
