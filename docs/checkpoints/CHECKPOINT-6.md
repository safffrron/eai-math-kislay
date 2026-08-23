# Checkpoint 6 — rounds 15–18

Date: 18 August 2026  
Scope: internal research checkpoint after the Week-1 submission  
Model: `Qwen/Qwen3.5-4B`

This is a factual working snapshot, not a course submission report. It freezes
the evidence and decisions from rounds 15–18 so later rounds can change the
frontier without rewriting what was known here.

## Frontier at the checkpoint

| bucket | retained candidate | exact charged bytes | n | accuracy | parse | truncation | acc\|finished | status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| A | none | — | 12 | .000 best | — | — | — | no viable representation |
| B | `b_postq_jsd_r8` | 1,657,231,034 | 560 | **.896** | .963 | .041 | .935 | provisional physical frontier |
| C | `c_nested_tail` | 3,359,426,040 | 560 | **.946** | .964 | .036 | .981 | provisional physical frontier |

Both Round-18 winners satisfy the conservative 1,682,400,000-byte B and
3,360,000,000-byte C ceilings. Both improve on the full 560-problem checkpoint
set, but neither paired comparison is statistically decisive. They are adopted
as current working frontiers and must be replicated before a Week-2 repository
is frozen.

## Round chronology

### Round 15 — robustness and behavioral recovery

- Independent C block-64 sensitivity seeds score `.930/.927`, reproducing the
  Round-14 mechanism.
- Equal-mean consensus scores `.920`; block32/128 score `.918`; boundary blend
  scores `.912`. More moments and a finer selector do not imply a better
  allocation.
- Four hard-target B adaptation profiles score `.832–.841`, below `.879`.
  Tail weighting improves conditional correctness but worsens truncation;
  boundary weighting does the reverse.
- Causal attribution remained incomplete because GPTQ calibration seed also
  changed.

### Round 16 — physical equivalence and B causality

- Raw physical C reproduces at `.932` and 3,350,409,198 bytes, resolving the
  expanded-versus-packed ambiguity.
- Same-byte power-of-two scale normalization scores `.923`; it has no maximum
  scale-error advantage and is rejected.
- B seed1505 is not harmful: unchanged rebuild `.857→.870` relative to seed0.
- Adapted BF16 ties `.879`, then falls to `.841` after seed-0 GPTQ; paired
  pre-GPTQ-only/physical-only flips are 42/21 (p=.011). Re-GPTQ erases the
  useful update.

### Round 17 — Fisher and physical headroom

- Activation at 3.359 GB scores `.909` and significantly regresses versus
  Round 16 (p=.035).
- Fisher scores `.912` at 3.350 GB and `.925` at 3.359 GB; square-root Fisher
  scores `.921`.
- More bytes are not monotonic when a fresh global knapsack may exchange old
  assignments. Global diagonal Fisher does not replace activation allocation.
- Decision: freeze every Round-16 width and spend remaining capacity only as
  an upward enhancement stream.

### Round 18 — monotonic C and charged B distillation

#### C allocation outcomes

| rank signal | bytes | upgraded blocks | upgraded weights | accuracy | paired incumbent/new only | p |
|---|---:|---:|---:|---:|---:|---:|
| activation | 3,359,384,929 | 188 | 35,946,496 | .909 | 23 / 10 | .035082 |
| weight error | 3,359,411,894 | 220 | 36,044,800 | .911 | 25 / 13 | .072951 |
| full Fisher | 3,359,402,920 | 214 | 35,913,728 | .925 | 20 / 16 | .617719 |
| **answer-tail Fisher** | **3,359,426,040** | **212** | **36,012,032** | **.946** | **9 / 17** | **.168638** |

Every arm starts from the exact Round-16 width map and permits only 6→8-bit
upgrades. Full and tail Fisher share 173 selected blocks (Jaccard .6838), while
tail overlaps activation/weight by only .0444/.0213. The `.925→.946`
difference under nearly identical bytes and component histograms establishes
that answer-specific location matters.

The tail gain is mainly termination recovery: compared with Round 16,
truncation falls `.050→.036`, mean generation falls `7,543→7,280`, and
`acc|finished` remains `.981`. On the hardest subsets it scores AIME25=.700 and
HMMT Feb25=.667; MATH-500=.978.

#### B objective outcomes

All arms use the exact R13 physical source, rank 8, 15,237,120 trainable
parameters, one 229-trace teacher cache and 29 optimizer steps. The teacher
cache contains 215,687 supervised positions over the retained 30k vocabulary;
top-64 ids carry mean probability mass .896178 and the grouped residual mass
is .103822.

| objective | charged bytes | accuracy | paired incumbent/new only | p | best loss step |
|---|---:|---:|---:|---:|---:|
| hard CE | 1,657,231,006 | .850 | 36 / 20 | .044047 | 25 |
| forward KL | 1,657,230,994 | .879 | 23 / 23 | 1.000000 | 22 |
| 50/50 CE+KL | 1,657,231,001 | .887 | 22 / 27 | .568172 | 22 |
| **grouped JSD** | **1,657,231,034** | **.896** | **23 / 33** | **.228806** | **22** |

Hard CE significantly regresses; KL exactly ties the incumbent; mixed is a
small positive bridge; grouped JSD is the winner. This matched ladder makes the
teacher distribution—not simply training or residual capacity—the useful
mechanism. JSD improves conditional correctness rather than merely shortening
generations.

Every soft objective reaches its best recorded loss before the final saved
step. Round 18 retained final adapters, so best-checkpoint selection is a known
unspent improvement. The JSD package has 25,168,966 bytes of B margin.

## Retained state

Retain on Pandu:

```text
checkpoints/r18/artifacts/c_nested_tail.pt
checkpoints/r18/artifacts/c_nested_tail.pt.json
checkpoints/r18/adapters/b_postq_jsd_r8/
checkpoints/r18/packages/b_postq_jsd_r8.json
checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz
checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz.keep_ids.json
```

Round 18 deleted the three losing C artifacts, three losing B adapters, the B
restore and teacher cache. Those are reproducible intermediates, not evidence.
Durable metrics live in the eight `experiments/records/r18_*` records and
`experiments/rounds/r18_checkpoint_refinement/archived-summary.json`.

## Instrumentation note

Round 18 completed 46/46 stages in 8h07 after an intentional GPU interruption
and safe resume. The total runtime and all final metrics are valid. Repeated
progress `complete` calls overwrote original `finished_at` timestamps, so the
collector's individual stage durations are invalid and must not be cited.
`scripts/49_round_progress.py` now treats completed tasks as immutable; a
regression test covers resume behavior.

## Decisions frozen here

1. Adopt B JSD `.896` and C tail-Fisher `.946` as provisional working
   frontiers, not statistically settled submission winners.
2. Replicate both before Week-2 freeze.
3. On B, retain the best adapter step and then test one larger rank within the
   measured margin; do not return to hard CE or merge-then-re-GPTQ.
4. On C, preserve the exact tail upgrade map; do not rerun a fresh global
   allocation under the assumption that more bits are automatically better.
5. The B JSD result satisfies the transfer gate for A. Reopen only a coherent
   globally distilled learned 2-bit control, and require nonzero n=12 accuracy
   before attempting an in-band 1/2-bit artifact.
6. Keep the frozen Week-1 submission repositories unchanged.

## Reproduction

```bash
git pull
./scripts/setup_round18.sh
./scripts/run_round18.sh 2,3 data/traces.jsonl
python scripts/57_collect_round18.py
```

The runner is resumable. Supplying `2,3,4` increases evaluation parallelism;
capture, packing and adapter training use the first listed GPU.
