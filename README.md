# Efficient AI — Qwen3.5-4B compression

CS6013 research repository. The final checkpoint is **Track 1: 10% and 20%**, due **23 November 2026, 11:59 pm** (timezone not specified). Models are evaluated on HMMT-level math. Frozen submissions live in [CS6013](https://github.com/safffrron/CS6013); this checkout is not a submitted model.

| Looking for | Start here |
|---|---|
| Current experiment | [R52 design, commands and resume instructions](experiments/rounds/r52_final_frontier/ROUND.md) |
| Best measured models | [Candidate shortlist](docs/planning/CANDIDATE-SHORTLIST.md) · [R51 results and failures](experiments/rounds/r51_dense_contest/ANALYSIS.md) |
| What we tried | [Research handoff](docs/HANDOFF.md) · `python scripts/experiment_lookup.py "method or candidate"` |
| Submitted models | [Week08 links and verification](docs/operations/MIDSEM-SUBMISSION.md) |
| Code and evidence | [Script guide](scripts/README.md) · [Library map](src/eaimath/README.md) · [Experiment archive](experiments/README.md) · [Docs index](docs/README.md) |

**While R52 is running:** leave the runner in its terminal. After an interruption, resume from the repo root in the existing `eai` environment with `./scripts/run_round52.sh 2,3` (substitute the available GPU IDs). No setup, cleanup or CPU preparation is needed for an unchanged, prepared checkout.

For old commands no longer in the working tree, use the [archived script snapshot](scripts/README.md#retired-entry-points). Checkpoints, training data and generations are machine-local. For development run `python -m pytest -q`; CPU tests do not certify full-model CUDA capacity.
