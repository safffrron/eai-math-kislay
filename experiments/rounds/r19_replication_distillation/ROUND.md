# Round 19 — replication, termination fields, and distillation depth

Status: **READY TO RUN**. Round 19 has eight physical candidates and is the
first post-checkpoint round. It follows the project rule that each round must
contain both depth from the previous winner and a genuinely new axis.

## Why this round

Round 18 produced provisional physical frontiers in both active bands, but its
paired improvements were not decisive: C `.932→.946` had 17 new-only versus 9
old-only answers (p=.169), and B `.879→.896` had 33 versus 23 (p=.229). Treating
either number as settled would be local optimization on one sensitivity sample
or one final adapter checkpoint.

Round 19 therefore answers four causal questions:

1. Does answer-tail Fisher reproduce on independent traces?
2. Is C's improvement specifically an answer-tail effect, a robust consensus,
   or simply an EOS/termination effect?
3. How much of B's gain was lost by storing step 29 instead of the best observed
   step 22?
4. After checkpoint selection is fixed, should B spend its remaining bytes on
   rank, teacher-cache fidelity, or answer-tail supervision?

## Research basis

The grouped-JSD premise remains grounded in [Unified Progressive
Quantization](https://arxiv.org/abs/2506.09104), which uses generalized JSD for
distillation-based QAT after a progressively quantized initialization.
[Reasoning-QAT](https://arxiv.org/abs/2601.14888) independently finds that
knowledge distillation is robust for low-bit reasoning and that domain-aligned
PTQ initialization matters. Our physical B source supplies both conditions.

A new August-2026 study of [offline top-K LLM
distillation](https://arxiv.org/abs/2608.03796) reports that cached top-100
teacher logits closely match online distillation and uses temperature 1. Round
19 tests that recipe against the exact Round-18 top-64/T=2 cache rather than
adopting it by citation. [Sparse Logit
Sampling](https://arxiv.org/abs/2503.16870) warns that top-K-only supervision
can be biased because it hides tail identities. Our grouped-other bucket keeps
the missing probability mass but not those identities; K=100 is a conservative
fidelity test before implementing an importance-sampled estimator.

The rank arm is motivated by [AdaLoRA](https://arxiv.org/abs/2303.10512) and
[QR-Adaptor](https://arxiv.org/abs/2505.03802): adaptation capacity is a byte
allocation problem, not a reason to assume rank 8 is optimal. This round first
tests the largest uniform rank that safely fits. Per-module adaptive rank is
gated behind evidence that extra rank helps at all.

## Portfolio

### Bucket C — four physical termination/allocation arms

All candidates preserve row block 64, group size 128, physical packing, and the
short2500 source.

| candidate | base allocation | new evidence | purpose |
|---|---|---|---|
| `c_tail_rep` | R16 `.932` map | independent 32-trace, final-128 Fisher, seed 1901 | direct replication of the R18 mechanism |
| `c_tail_consensus` | R16 map | geometric consensus of seeds 1801 and 1901 | robust intersection of independent importance fields |
| `c_eos` | R16 map | 64-trace EOS-only Fisher, seed 1902 | direct termination-specific breadth arm |
| `c_tail_plus` | exact R18 `.946` map | independent tail-128 Fisher | spend roughly the last 0.5 MB without changing any R18 width |

The first three allocate to a 3,359,000,000-byte tensor target. `c_tail_plus`
uses a 3,359,500,000 target; the physical packer still enforces the exact
3,360,000,000-byte disk ceiling. Every report must show zero downgrades.

The consensus cache normalizes each module's Fisher vector before taking a
geometric mean. This prevents one trace sample's arbitrary gradient scale from
dominating while requiring a direction to be important under both samples.
Round 15's activation consensus failed, so this remains a falsifiable
robustness arm—not an assumption that averaging is beneficial.

### Bucket B — four physically charged grouped-JSD arms

All candidates start from the exact retained R13 physical body and are trained
after quantization. Every arm saves the adapter state with the lowest observed
training objective rather than blindly saving the final step.

| candidate | rank | teacher cache | positions | purpose |
|---|---:|---|---|---|
| `b_jsd_r8_best` | 8 | top64, T=2 | all | exact best-checkpoint correction/replication |
| `b_jsd_r14_best` | 14 | top64, T=2 | all | spend almost all remaining B bytes on capacity |
| `b_jsd_r14_k100t1` | 14 | top100, T=1 | all | current offline-KD cache/temperature recipe |
| `b_jsd_r14_tail` | 14 | top64, T=2 | final 128 cached positions per trace | transfer C's answer-tail specificity into B distillation |

Rank 14 is projected to put the charged representation around 1.680 GB. The
projection is not accepted as evidence: `55_validate_adapter_representation.py`
counts every actual adapter/config/base/keep-id byte and aborts above
1,682,400,000.

## Promotion and retention

- C: n=30 ≥.85, n=100 ≥.91, then n=560.
- B: n=30 ≥.70, n=100 ≥.82, then n=560.
- The comparison baselines are the Round-18 provisional `.946` C and `.896` B
  generations, with paired exact tests.
- A new retained frontier must be physically valid and exceed the corresponding
  Round-18 accuracy at n=560.
- If no arm wins, all new large artifacts/adapters are deleted and Round 18
  remains canonical.
- Sensitivity and teacher caches are reproducible and deleted at completion;
  allocation reports, training curves, packages, generations and summaries are
  durable evidence.

## Evidence contract

`scripts/59_collect_round19.py` reports:

1. final funnel, exact bytes and margins;
2. independent/consensus/EOS cache provenance;
3. C upgraded blocks, weights, R18-map overlap and zero-downgrade checks;
4. B final versus selected steps, selected/final losses, rank, cache and
   position profile;
5. paired flips against both Round-18 frontiers;
6. per-dataset n=560 metrics, trustworthy stage timings and diagnostics.

Progress is persistent and printed every ten minutes. Interruption terminates
the active process tree; rerunning the same command resumes completed stages
without overwriting their timings.

## Run

```bash
git pull
./scripts/setup_round19.sh
./scripts/run_round19.sh 2,3 data/traces.jsonl
python scripts/59_collect_round19.py
```

Three GPUs (`2,3,4`) are supported. They accelerate independent evaluation
shards; capture, packing and training use the first listed GPU.
