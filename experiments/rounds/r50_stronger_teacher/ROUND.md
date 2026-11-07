# Round 50 — stronger teacher, longer horizon, deployed-model learning

Status: **COMPLETE — REVIEWED, 8 November 2026**. No submission changed.

[Analysis](ANALYSIS.md) and [failure review](FAILURE-REVIEW.md): all16 physical
exports fit, but every learned trajectory regresses. B teacher8k fresh54/256
versus parent242;188 paired losses, zero gains. Larger9B teacher contest34/63
versus adapted4B43/63. Real29,949-token prefixes do not compensate for sparse
labels and destructive learning. Keep the retained A/B parents; no R50 promotion.
Five answer-equivalence false negatives found in sampled C-QTIP failures are
documented separately; frozen scores and the active R51 protocol are unchanged.

The original design and run instructions below are historical/reproducibility
context, not a recommendation to rerun these failed recipes unchanged.

## Why this round, rather than another precision sweep?

[R49](../r49_precision_recovery/ANALYSIS.md) found a useful B output-projection
upgrade, but fixed-code gains were weak and all cold-A variants collapsed.
Teacher-forced loss improvements did not reliably improve generation. CE-only
was rejected by a KL-dominated selector without testing its learned policy.

R50 changes the information source, trainable capacity, horizon and selection
criterion. It is **sequence distillation with physical compression**, not a new
quantizer or a claim that all literature has been exhausted. Prior R39/R45/R46
canonical/repair and R47 outcome learning are not erased: this reopens learning
with a different teacher, successful canonical-PTQ parents, much larger B/C
residual capacity, and real long prefixes rather than another short2500 KL run.

## Research basis and limitations

- [Qwen3.5-9B official model card](https://huggingface.co/Qwen/Qwen3.5-9B)
  reports stronger math results than its 4B sibling. This motivates the teacher;
  it does not establish a gain on our data. Pin its HF revision on first use.
  The runner evaluates 9B and our actual adapted short2500 source on dev/contest
  as **uncompressed diagnostics**; neither is a size-eligible submission.
- [OpenThoughts data-recipe research](https://arxiv.org/abs/2506.04178) supports
  investigating supervision quality and sourcing, not just quantization error.
  We do **not** download that1.2M corpus or claim to reproduce its training.
- [QTIP](https://arxiv.org/abs/2406.11235) remains the B numerical base. Our new
  stored low-rank correction is not full QTIP SU/SV fine-tuning.

Only official public TRAIN questions are used for teacher generation. The
teacher receives the question, **not the reference answer**. Two independently
seeded thinking completions, up to30,000 new tokens, are checked against the
reference. Retain the first completed answer-matching draw, not the shortest.
An answer check is not a proof certificate. No teacher or answer retrieval is
needed when evaluating/restoring a submitted student.

## Eight trajectories, sixteen physical candidates

| Trajectory | Starting representation | Learned capacity | Targets / input horizon |
|---|---|---|---|
| `b_canonical` | R49 QTIP GDN-out4 | rank16 on200 projections | canonical /30,720 |
| `b_teacher8k` | same | same | 75% verified9B,25% canonical /8,192 |
| `b_teacher30k` | same | same | same /30,720 |
| `c_canonical` | R48 HQQ6/embed4 | rank32 on200 projections | canonical /30,720 |
| `c_teacher30k` | same | same | 75% verified9B,25% canonical /30,720 |
| `c_uniform_teacher30k` | retained uniform6 | rank32 on200 projections | same /30,720 |
| `a_canonical` | R44 offline-JSD p2 | existing centroids + existing residual factors | canonical /30,720 |
| `a_teacher30k` | same functioning A, **not cold QTIP A** | same | 75% verified9B,25% canonical /30,720 |

Every trajectory exports updates128 and384. Thus16 checkpoints, **not16
independent algorithms**. A assignments remain fixed; this is not full-weight
training, and the existing residual tree's intermediate BF16 rounding is kept.
B rank16 adds about61MB of uncompressed factors; C rank32 about122MB. Exact
whole-directory bytes decide eligibility: ceilings864M/1,728M/3,456M bytes.
Representation changes can alter lossless compression; no prospective A size
guarantee. Oversized candidates are reported, not silently retargeted.

Canonical/teacher pairs share accepted questions, ordering, capacity and384-step
schedule. Teacher training includes25% canonical anchors. The B8k/30k pair
isolates available prefix horizon; long examples are not dropped to enforce
brevity. Short views retain the original beginning and never append artificial
EOS. Sampling64 completion-label positions per example bounds output-logit
memory; half emphasize the final quarter. This is not dense loss on every token.

Train batch1, accumulation4, gradient checkpointing, AdamW, gradient clip1;
B/C LR3e-5 and A5e-6 with cosine decay to10%. No teacher model is resident during
student backward. Resumable optimizer/parameters/RNG save every16 updates.
Both predeclared exports are tested; **no minimum-KL/identity veto**.

## Data and measurement

- Pool:1,024 questions,768 MATH (prefer levels4/5) +256 GSM. Symbolic MATH
  answers are now allowed; missing-diagram/proof-only tasks are excluded.
- Fresh hard256 MATH and dev64 (48hard MATH+16GSM) reserved before generation,
  excluding every indexed historical question. Training excludes historical
  evaluation questions; reuse of prior TRAIN questions is allowed and recorded.
- Require at least256 accepted teacher questions, including128 MATH, or stop
  visibly. No silent training on a tiny low-yield subset.
- Two exports per trajectory run dev64; correctness, then parse, then earlier
  update chooses the checkpoint. A fully collapsed32-question early stop is
  inherited from the tested evaluator. At least2/64 correct needed to proceed.
- One selected candidate per trajectory runs main560, GSM400, contest63 at
  seeds4510 and4520. Six retained controls participate; matching R49 panels are
  reused with original runtime provenance, new dev/fresh are actually evaluated.
- Freeze top1A/top2B/top2C using50% contest +25%main +25%GSM. Those and all six
  controls get **new hard fresh256**. Its labels never select a model.
- BF16, thinking, T1, top-p.95, top-k20, presence1.5, repetition1,32,000 output
  tokens **per question**. No inference teacher, voting or extra answer tools.

Main/GSM/contest are exposed research panels. GSM400 has50related families;
the two contest seeds repeat63questions. Exact normalized exclusion does not
certify semantic deduplication or pretraining cleanliness. Teacher/source
diagnostics never enter the training assembly. Historic checker labels remain
unchanged; wrong-answer excerpts and paired flips are exported for review.

## Run / resume on Pandu

If the GPUs are busy, prepare the independent CPU work first:

```bash
cd ~/projects/eai-math-kislay
conda activate eai
git pull
./scripts/prepare_round50_cpu.sh
```

This hides all GPUs, runs the tiny CPU setup, downloads the pinned teacher,
freezes data/exclusions, caches teacher/student prompts and canonical token IDs,
and restores the six unique compressed parents sequentially. Multiple learning
arms and control evaluations then share each decoded parent instead of restoring
it repeatedly. Completed files survive interruption; the same prep command
resumes. It refuses to change inputs while the R50 runner is active.

The optional BF16 cache costs about **50 GiB** additional disk. For lightweight
download/data/token preparation only, use
`./scripts/prepare_round50_cpu.sh --skip-restores`; model restoration will then
remain in the GPU-run workflow. Shared copies are retained for later reuse;
do not delete them during an active run.

After CPU prep completes, start directly when GPUs become available:

```bash
unset CUDA_VISIBLE_DEVICES
./scripts/run_round50.sh 2,3 data/traces.jsonl
```

No separate setup is needed after this preparation. The runner rechecks the
small cached input identities, then starts teacher generation. Model loading
and kernel compilation still happen at GPU startup. Teacher-completion
tokenization and packaging newly trained models cannot happen in advance:
they depend on GPU results. This is not a promise of continuous GPU occupancy.

Alternatively, without CPU prewarming:

```bash
cd ~/projects/eai-math-kislay
conda activate eai
git pull
unset CUDA_VISIBLE_DEVICES
./scripts/setup_round50.sh
./scripts/run_round50.sh 2,3 data/traces.jsonl
```

Same run command resumes. You may change physical GPU IDs or count after
stopping the runner: individual teacher jobs are keyed by question/draw, not
shard count. Successful independent workers finish if another fails; no later
jobs start after failure. Error excerpts appear immediately in the main terminal.

```bash
./scripts/run_round50.sh 3 data/traces.jsonl --gpu-memory-utilization 0.75 --max-num-seqs 8
python scripts/269_collect_round50.py
```

Memory fraction controls **vLLM generation only**, not training allocation.
Use free48GB GPUs for long-context backward. Default generation.90; teacher
concurrency capped8, student evaluation32. No reservation/dummy GPU workload.
Expect a multi-day run, roughly2–4days on two free48GB GPUs; this is an estimate,
not measured throughput. Long accepted traces and fallback kernels may extend it.

The first teacher download needs internet and approximately19.3GB. Data/setup
are cached; no torch/transformers/vLLM upgrade. Keep R44 A, R49 `b_qtip_out4`,
R48 QTIP B/C and HQQ6, retained uniform6, short2500 source, and R49 data/evidence.
No R48 Hessian or old GPTQ build is required. New retained packages roughly30–40GB,
teacher~19GB, optimizer snapshots severalGB, two workers' temporary restores up
to~35GB plus data/logs: allow around100GB incremental headroom. Decoded copies
are evicted after use unless they are explicitly shared CPU-prepared parents;
allow about150GB incremental headroom with that optional cache. Compressed
candidates and evidence are not deleted.

Return `runtime/evidence.json`, `failure-examples.json`, `final-evidence.txt`.
They include teacher yield/lengths, actual training horizons, physical sizes,
changed weights, early/late decisions, controls, paired flips and error excerpts.

### 7 November grading hotfix (no experiment restart)

The supplied live log failed after63/63 completions in `c_uniform_teacher30k`:
a generated numeric answer exceeded float range during fallback grading.
Catch numeric overflow without changing ordinary comparison tolerance; retain
symbolic and exact-string fallback. The engine shutdown was a consequence.
The shared evaluator now saves `pending-generations.jsonl` before grading,
then atomically commits graded results and removes the pending batch. A later
grading exception remains visible and can resume from raw text without a GPU;
it does not automatically mark answers wrong. No sampling/selection change.

Already-completed work is reused by the same run command. The batch lost by
the old evaluator cannot be recovered from its progress log and must generate
again. Stop any still-running old invocation before pulling this fix. No
checkpoint cleanup or retraining is needed for this grading failure.

Validation:631 passed,7 skipped locally with isolated Transformers5.14.1
dependencies. Includes oversized numeric answers, grader-failure raw recovery
without model loading, post-commit interruption, stale-panel rejection and
unchanged dev32 stopping. No full4B CUDA rerun on this development host.

## Validation boundary

Local unit and tiny native32-layer hybrid-Qwen tests cover both200-projection
learning paths, nonzero gradients, exact preserved parent, nested A residuals,
offline package reload and equal BF16 logits. These **do not certify** full4B
30k CUDA memory or9B vLLM capacity; Pandu is the first full-scale run. No
accuracy gain or official-evaluator pass is claimed before evidence arrives.
