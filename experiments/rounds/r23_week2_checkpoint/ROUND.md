# Round 23 — Week-2 matched bake-off and checkpoint freeze

Status: **READY**

Round 23 is deliberately operational rather than exploratory. Rounds 19–22
did not move either live frontier, and the submission deadline is tomorrow.
This round therefore compares every distinct retained submission contender
under one evaluator, freezes a per-band decision before holdout, and produces
the evidence needed for `WEEKLY-CHECKPOINT-2.md`.

## Frozen roster

| candidate | band | charged bytes | origin | role |
|---|---|---:|---|---|
| `b_r18_jsd` | B / 20% | 1,657,231,034 | Round 18 | best observed physical B; base plus grouped-JSD rank-8 residual |
| `b_r13_base` | B / 20% | 1,626,680,806 | Round 13 | simpler adapter-free robust fallback |
| `c_r18_tail` | C / 40% | 3,359,426,040 | Round 18 | best observed physical C |
| `c_r16_raw` | C / 40% | 3,350,409,198 | Round 16 | independently reproduced robust C reference |
| `c_w01_block64` | C / 40% | 3,350,387,629 | Week 1 | already submission-tested physical fallback |

This is a combined top five across the two targets we can credibly submit. It
contains every retained, physically distinct contender with a real selection
case. Round-19 through Round-22 losers are not regenerated merely to create a
larger table; their durable evidence already shows that they did not beat the
frontiers and their retention contracts deleted them.

## Three-protocol contract

Every candidate runs with the same generation configuration:

- gate: hard MATH-500 subset, n=100;
- checkpoint: MATH-500 + AIME 2025 + HMMT February 2025, n=560;
- holdout: AIME 2026 + HMMT February 2026, n=63;
- `max_new_tokens=32768`, `repetition_penalty=1.20`, vLLM backend.

Selection is per band and uses only the matched n=560 checkpoint. The fixed
tie-break order is checkpoint accuracy, lower truncation, higher
accuracy-when-finished, smaller charged representation, then frozen roster
order. `scripts/67_select_round23.py` hashes every physical file and both
selection tiers into `experiments/weekly/week02/selection-precommit.json`.
It refuses to overwrite a changed precommit. Only after this file exists does
the runner evaluate all five holdouts. Holdout is reported as external
robustness evidence and cannot change the selected model.

This ordering reconciles two requirements: all five receive all three
evaluations, while the small holdout is not repeatedly used as a model-selection
set.

## Representation and resume guarantees

- The R18 B candidate is charged as the exact R13 `.ptz`, vocabulary IDs, and
  all retained adapter files. `55_validate_adapter_representation.py` audits
  its rank and exact bytes before evaluation.
- R13 B uses the exact retained artifact and IDs; it is not rebuilt because a
  different GPTQ calibration can produce a different model.
- R18 C and the Week-1 C fallback are exact retained artifacts.
- If the robust R16 C artifact was cleaned, it is deterministically repacked
  from the retained short2500 source and exact seed-1501 allocation map, then
  physically validated before use.
- Evaluation summaries are resumable. Restored BF16 directories are caches and
  are deleted after each phase; all compact contenders remain until submission
  is independently reconstructed.
- Interrupting the runner terminates descendants. Rerunning the same command
  skips completed summaries and preserves the frozen selection.

## Evidence and interpretation

`scripts/68_collect_round23.py` requires all 15 completed evaluations, hashes
every summary and generation file, verifies the precommit predates holdout,
and prints paired checkpoint/holdout flips within each band.

Possible outcomes are predeclared:

- R18 wins matched B: submit the residual representation and build a clean TA
  restore path that applies it after restoring the base artifact;
- R13 wins matched B: prefer its simpler standalone artifact despite the lower
  historical point estimate;
- R18 wins matched C: submit the exact best-observed artifact but document its
  failed allocator replication honestly;
- R16 wins matched C: prefer the robust block-64 model;
- Week-1 wins matched C: treat operational simplicity and repeated clean
  reconstruction as the decisive evidence.

No historical `.946` or `.896` is automatically promoted. The matched run is
the selection evidence.

## Runtime and commands

The suite has 28 stages and should take roughly **6–10 hours on two RTX 6000
Ada GPUs**, depending on generation length and artifact restore speed. A third
GPU accelerates all evaluation shards. The heartbeat is intentionally only
once every 20 minutes.

```bash
git pull
./scripts/setup_round23.sh
./scripts/run_round23.sh 2,3 data/traces.jsonl
python scripts/68_collect_round23.py
```

Do not set `CUDA_VISIBLE_DEVICES`; the runner clears any inherited mask and
maps the physical IDs supplied on the command line.
