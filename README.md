# Efficient AI — Qwen3.5-4B compression

Research code for CS6013: mathematical reasoning at **10%, 20%, and 40%**
checkpoint-size targets. This is the experiment repository; frozen TA-facing
releases live in [CS6013](https://github.com/safffrron/CS6013).

## Current state

Research is reviewed through **Round46**: shorter answers did not reliably
improve correctness. [Round47](experiments/rounds/r47_outcome_learning/ROUND.md)
tests correctness-reward learning against matched solution training and is running.
[Round48](experiments/rounds/r48_canonical_frontier/ROUND.md) has an initial
upstream-PTQ tranche built, not measured; the full campaign remains incomplete. Week08 selections are
A **hidden8**, B **tile-weight**, and C **Week2 nested-tail**, repackaged without
changing its decoded text weights. Local research scores are not TA scores.

- [Start here: current handoff](docs/HANDOFF.md)
- [Candidate scores and submission history](docs/planning/CANDIDATE-SHORTLIST.md)
- [R46 analysis and failures](experiments/rounds/r46_verified_continuations/ANALYSIS.md)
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

Next run: `./scripts/setup_round48.sh`, then
`./scripts/run_round48.sh 2,3 data/traces.jsonl` on available GPUs; leave R47 running.
Same command resumes; generation
memory can be set with `--gpu-memory-utilization 0.65 --max-num-seqs 8`.
This does not cap training memory. Optional checkpoint cleanup:
`python scripts/228_cleanup_postmidterm.py --drop-rejected` previews the scope;
read it before adding `--apply` (discarded losing weights are not recoverable).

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
