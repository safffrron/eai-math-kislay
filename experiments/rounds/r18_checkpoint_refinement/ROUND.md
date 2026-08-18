# Round 18 — checkpoint refinement

Status: **COMPLETE**. This was the long Week-2 checkpoint round. It resolved
two different open questions rather than optimizing one local choice eight
times.

## Final result

Round 18 produced new physical frontiers in both active bands.

| candidate | band | disk bytes | n | accuracy | parse | truncation | acc\|finished |
|---|---:|---:|---:|---:|---:|---:|---:|
| `c_nested_act` | C | 3,359,384,929 | 560 | .909 | .952 | .052 | .957 |
| `c_nested_weight` | C | 3,359,411,894 | 560 | .911 | .950 | .054 | .960 |
| `c_nested_fisher` | C | 3,359,402,920 | 560 | .925 | .954 | .046 | .970 |
| **`c_nested_tail`** | **C** | **3,359,426,040** | **560** | **.946** | **.964** | **.036** | **.981** |
| `b_postq_hard_r8` | B | 1,657,231,006 | 560 | .850 | .950 | .061 | .905 |
| `b_postq_kl_r8` | B | 1,657,230,994 | 560 | .879 | .961 | .050 | .923 |
| `b_postq_mixed_r8` | B | 1,657,231,001 | 560 | .887 | .957 | .055 | .938 |
| **`b_postq_jsd_r8`** | **B** | **1,657,231,034** | **560** | **.896** | **.963** | **.041** | **.935** |

The C winner is a true successive-refinement result. It freezes all Round-16
widths and upgrades 212 row blocks / 36,012,032 weights from 6 to 8 bits using
9,003,008 added tensor bytes. No block is downgraded. Relative to the `.932`
physical incumbent it has 17 new-only versus 9 incumbent-only correct answers
(two-sided exact McNemar p=.168638). The direction is encouraging but not yet a
replication-grade statistical claim. Its gain is primarily termination:
truncation falls `.050→.036`, mean generation falls `7,543→7,280`, and
`acc|finished` remains `.981`.

Full-completion and answer-tail Fisher select substantially related but not
identical upgrades: 173 shared blocks and Jaccard overlap .6838. Their nearly
identical total bytes and component-width histograms score `.925` and `.946`,
respectively. The location of the tail-specific blocks, not nominal precision,
is therefore the measured mechanism. Activation and weight rankings have very
little overlap with tail Fisher (Jaccard .0444 and .0213) and both regress.
Proxy-gain magnitudes are not compared across caches because their
normalizations differ.

The B result cleanly separates learning objectives on the same physical source,
rank, initialization and 29-step schedule. Hard CE significantly regresses the
`.879` incumbent (36 incumbent-only versus 20 new-only, p=.044047); KL ties it
exactly (23/23); mixed improves to `.887`; grouped JSD reaches `.896` (33
new-only versus 23 incumbent-only, p=.228806). Unlike C, the JSD gain is not a
termination-only effect: parse/truncation are slightly worse than the old
`.879` artifact while conditional correctness is higher. Teacher-distribution
matching after quantization is the useful mechanism.

All four B objectives reached their best recorded training loss before the
final step (hard at 25; KL/mixed/JSD at 22) and finished worse at step 29. The
current artifacts store the final adapters, so best-checkpoint retention/early
stopping is the first depth follow-up. The JSD representation still has
25,168,966 bytes of B margin.

### Retention and diagnostics

- retained: `checkpoints/r18/artifacts/c_nested_tail.pt` and metadata;
- retained: `checkpoints/r18/adapters/b_postq_jsd_r8/` and its charged package
  report;
- deleted: the three losing C artifacts, three losing B adapters, restored B
  cache, and teacher cache; all are reproducible from retained sources;
- teacher cache: 229 traces, 215,687 supervised positions, retained-vocabulary
  top-64 mass .896178, 86,369,241 physical bytes;
- tail Fisher: 32 traces, 32,704 tokens, 4,096 supervised answer-tail tokens,
  248 linear modules, mean loss .353302;
- the run completed 46/46 stages in 8h07 after a safe interruption/resume;
- serialized repack and scale-error fields are expected audit measurements,
  not runtime errors.

Repeated progress `complete` calls overwrote individual stage finish times
after resume. Therefore only the total runtime is accepted from this run; the
per-stage timing table is rejected. `scripts/49_round_progress.py` now makes a
completed task immutable, with a regression test.

### Decision

Adopt `c_nested_tail` and `b_postq_jsd_r8` as **provisional current physical
frontiers**. Both beat their incumbents on the complete 560-problem checkpoint
set and satisfy exact physical ceilings. Because neither paired improvement is
statistically decisive, replicate them before freezing a Week-2 submission.
The successful JSD premise also unlocks the previously gated A experiment:
global teacher-distribution training of a coherent learned 2-bit control before
attempting an in-band mixed 1/2-bit artifact.

## Premises

The physical Bucket-C frontier is Round 16's raw-scale block64 artifact:
3,350,409,198 disk bytes and .932 checkpoint accuracy. Round 17 showed that a
fresh global reallocation can regress even when it receives another 9 MB.
Round 18 therefore freezes every Round-16 block width and permits only upward
width transitions. The extra stream is a successive-refinement layer.

The Bucket-B frontier is the retained Round-13 `m3l4a8e8` physical artifact:
1,626,481,790 bytes and .879 checkpoint accuracy. Hard-target training before a
new GPTQ pass lost its benefit. Round 18 instead trains a small LoRA correction
directly on the restored quantized source, stores that correction as part of
the compressed representation, and never requantizes it.

Bucket A is intentionally gated. Every global 1–2-bit cold start through Round
14 scored zero. The new distillation objective must first demonstrate recovery
on the viable B source; a later round can then transfer the winning objective
to learned 2-bit training without conflating two unproven mechanisms.

## Research basis

This is not a generic LoRA sweep. `LLM-QAT` established data-free teacher
generation as a low-bit training signal (https://arxiv.org/abs/2305.17888),
`Reasoning-QAT` found knowledge distillation substantially more robust than
plain language-model loss for low-bit reasoning models
(https://arxiv.org/abs/2601.14888), and `UPQ` uses generalized
Jensen–Shannon distillation during progressive precision reduction
(https://arxiv.org/abs/2506.09104). Round 18 transfers those objective choices
to a different, tightly controlled premise: a small residual learned *after*
the exact physical GPTQ artifact, so its correction is not erased by a later
projection. The top-64 teacher cache follows the practical retained-logit
pattern documented for Qwen3.5 GKD in ms-swift
(https://github.com/modelscope/ms-swift/blob/main/docs/source_en/BestPractices/Qwen3_5-Best-Practice.md).

For the later A branch, LC-QAT's learned discrete affine mapping is the more
relevant end-to-end mechanism than another local layer reconstruction pass
(https://arxiv.org/abs/2606.10531). It is recorded here as the transfer target,
not silently bundled into this round.

## Portfolio

### C: monotonic enhancement of the `.932` artifact

All four arms start from the exact Round-16 allocation, use row blocks of 64,
and target 3,359,000,000 tensor bytes (below the 3.36 GB physical ceiling after
headers). A hard invariant rejects any downgrade.

| Candidate | Ranking signal for the added bytes | Role |
|---|---|---|
| `c_nested_act` | sequence activation second moments | strongest historical signal |
| `c_nested_weight` | plain reconstruction error | non-task-aware control |
| `c_nested_fisher` | full completion diagonal Fisher | Round-17 secondary signal |
| `c_nested_tail` | last 128 answer tokens' Fisher | answer/termination-specific signal |

The evidence records old→new width transitions, upgraded blocks and weights,
added bytes, predicted distortion reduction, component allocation, and pairwise
upgrade-set overlap. This will tell us *where* each method spent its capacity,
not only whether its final sample was correct.

### B: physically stored recovery after quantization

One teacher cache is computed from the short-correct BF16 source over the exact
30k retained vocabulary. At each supervised position it stores the top 64
probabilities plus a single probability mass for all other retained ids. Four
rank-8 full-projection adapters then share the same initialization, records,
optimizer, and two-epoch schedule:

| Candidate | Objective |
|---|---|
| `b_postq_hard_r8` | restricted-vocabulary hard CE |
| `b_postq_kl_r8` | temperature-2 forward KL |
| `b_postq_mixed_r8` | 50% hard CE + 50% KL |
| `b_postq_jsd_r8` | grouped Jensen–Shannon distillation |

The representation validator charges the canonical `.ptz`, keep-id file, all
adapter weights/configuration, and the training manifest against the exact
1,682,400,000-byte B ceiling. Evaluation reconstructs a fresh model from those
files before every arm; a training-time merged checkpoint is never trusted.

## Promotion and checkpoint rules

- C: n=30 accuracy at least .85, then n=100 at least .91, then n=560.
- B: n=30 accuracy at least .70, then n=100 at least .82, then n=560.
- A new frontier requires n=560 and a valid physical representation.
- A C arm must exceed `.932`; a B arm must exceed `.879`.
- Paired flips, parse/truncation behavior, per-dataset metrics, and exact bytes
  are considered alongside raw accuracy before the checkpoint decision.

## Evidence contract

`scripts/57_collect_round18.py` prints both outcome and mechanism evidence:

1. final funnel metrics and physical margins;
2. C allocation transitions, distortion reduction, and upgrade-set overlap;
3. teacher-cache coverage and retained probability mass;
4. every adapter's first/final/best losses, gradient norms, trainable and disk
   bytes, and reconstruction path;
5. paired flips against the R16 C and R13 B generations;
6. per-dataset accuracy/truncation for every n=560 arm;
7. actual per-stage timings and diagnostic log matches.

The terminal heartbeat is deliberately only once every ten minutes. Persistent
weighted progress remains available in `.work/r18/progress.json`.

## Run

```bash
git pull
./scripts/setup_round18.sh
./scripts/run_round18.sh 2,3 data/traces.jsonl
python scripts/57_collect_round18.py
```

Three GPUs are allowed (`2,3,4`), but they only increase evaluation parallelism;
capture, packing, and adapter training use the first listed GPU.
