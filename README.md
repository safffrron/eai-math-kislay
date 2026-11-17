# Efficient AI — Qwen3.5-4B compression

Research code for CS6013: mathematical reasoning at **10%, 20%, and 40%**
checkpoint-size targets. This is the experiment repository; frozen TA-facing
releases live in [CS6013](https://github.com/safffrron/CS6013).

## Current state

Final checkpoint: **Track 1, 10% and 20% only**, due **23 November 2026,
11:59 pm** (timezone not stated in the announcement). Evaluation is HMMT-level,
not necessarily HMMT. [Next-round priorities](docs/planning/PLAN.md): A/B,
HMMT-driven selection and separate hard-contest confirmation.

[Round51 is complete and reviewed](experiments/rounds/r51_dense_contest/ANALYSIS.md):
20 trajectories, 64 new size-valid exports, 91 evaluation panels. No clear new
frontier: B sparse step 32 ties its parent at 49.21% mean HMMT-dev accuracy;
A does not improve. Keep the R49 B parent and sparse challenger, and the R44 A
fallback. [Final Round52](experiments/rounds/r52_final_frontier/ROUND.md) is built:
WaterSIC/Babai entropy PTQ, best-iterate AQLM, Deletion Tuning and output-aware
B recovery; results pending. Week08 selections remain
A **hidden8**, B **tile-weight**, and C **Week2 nested-tail**, repackaged without
changing its decoded text weights. Local research scores are not TA scores.

- [Start here: current handoff](docs/HANDOFF.md)
- [Candidate scores and submission history](docs/planning/CANDIDATE-SHORTLIST.md)
- [R51 analysis and failures](experiments/rounds/r51_dense_contest/ANALYSIS.md)
- [Week08 release links and verification](docs/operations/MIDSEM-SUBMISSION.md)
- [Documentation](docs/README.md) · [script guide](scripts/README.md) · [library map](src/eaimath/README.md)

## Working on Pandu

Use the existing Python 3.11 `eai` environment. Do not upgrade the research
CUDA stack to match the separate official evaluator, or rerun an old round
after its training state has been cleaned.

```bash
conda activate eai
git pull
python scripts/experiment_lookup.py "method or candidate"
python scripts/99_workspace_audit.py
```

Do not restart the completed R51 campaign just to update its analysis. Preserve
its shortlisted candidates and R52 inputs. Prepare/run the final round:

```bash
./scripts/setup_round52.sh
./scripts/prepare_round52_cpu.sh
./scripts/run_round52.sh 2,3
```

After interruption, rerun only the last command with available GPU IDs.
Before starting R52, `python scripts/289_cleanup_completed_r51.py` previews
completed R51 scratch cleanup. Optional `--prune-r51` also discards lower-ranked
exports, keeping top10 per band, finalists and bound inputs. Read the preview
before adding `--apply`; discarded weights are not recoverable. See
[current retention policy](docs/operations/POST-MIDTERM-RETENTION.md).

Each round's `ROUND.md` records its commands, inputs and evaluation policy.
For local development: `python -m pytest -q`. Tests need the project dependencies
and pytest; they do not establish full-model CUDA compatibility.

## Repository map

| Path | Purpose |
|---|---|
| `src/eaimath/` | Compression, reconstruction, evaluation and research modules |
| `scripts/` | Stable CLI entry points; see the guide before running |
| `experiments/` | Reviewed per-round evidence and exact result records |
| `docs/` | Current decisions, research trees and historical checkpoints |
| `submissions/` | Release templates/reproduction code, not live model weights |
| `tests/` | CPU/unit, tiny-model and workflow regressions |
| `reference/` | Original examples only—not the authoritative project rules |

Weights, training data, raw generations and scratch environments stay ignored
on the GPU server. Cleanup defaults to preview; preserve compressed candidates
and evidence. See [retention and naming](docs/operations/NAMING-CONVENTIONS.md).

Before proposing a repeated experiment, consult the lookup and
[research plan](docs/planning/PLAN.md). Prior rounds and releases are historical:
a high old score may use a different sampler, vocabulary or size denominator.
