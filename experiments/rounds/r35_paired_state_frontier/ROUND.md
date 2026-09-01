# Round 35 — paired-state frontier

Status: **COMPLETE — NO FRONTIER**. Designed 2026-08-31; completed 2026-09-01.

The retained target is the physical Round-34 `mlp4_v24k`: **507/560 (90.54%)**,
1,776,135,539 artifact bytes. R13's smaller 493/560 model remains a control.
This round concentrated on B because R34 opened a coherent higher-capacity
base; it did not restart collapsed A cold starts or claim all C ideas exhausted.

## Outcome

AutoRound-200 led the reused checkpoint at 510/560, but reversed to 260/280
versus R34's 261/280 on confirmation and 30/60 versus 34/60 on the 65k suite.
It is not promoted. `v24_e8` tied R34 exactly. All four residual arms regressed;
paired and tail variants lost 21 and 25 net questions (p=.00646 and .00102).
Only nine training rollouts failed, so the guard was underpowered, while each
paired fit changed over 3.14B restored weights. The maintained numerical and
causal record is [archived-summary.json](archived-summary.json).

## The hypothesis and the nine challengers

Prior residual training mostly fitted local weight error or teacher logits on
short prefixes. Here, the exploratory hypothesis is that **paired teacher and
compressed-model states at actual late reasoning positions** reveal a different
error, and that explicitly protecting already-correct student trajectories can
reduce destructive corrections. The solver itself is classical reduced-rank
ridge regression. Neither low-rank compensation nor asymmetric reconstruction
is claimed as a new invention. See the [primary-source survey](../../../docs/research/PAIRED-STATE-SURVEY-2026-08-31.md).

| Arm | What changes | Causal purpose |
|---|---|---|
| `v24_e8` | W8 retained embeddings, same 24k IDs | Embedding precision on the exact R34 body |
| `v30_e4` | Nested 30k IDs, W4 embeddings | Vocabulary capacity on the exact R34 body |
| `v30_e8` | Nested 30k IDs, W8 embeddings | Complete the 24k/30k × W4/W8 attribution grid |
| `ar_rtn` | Official AutoRound optimized RTN, no learned iterations | Canonical quantizer initialization control |
| `ar_200` | Official AutoRound, 200 learned-rounding iterations/block | Canonical method not previously faithfully tested here |
| `local_r16` | Input-weighted local quantization residual, rank 16 | EoRA-motivated local compensation control; not a verbatim EoRA reproduction |
| `paired_r16` | Teacher-output minus student-output at matching positions | Add accumulated upstream error to the target |
| `tail_r16` | Same paired target, 4× final-position weighting | Test true-tail rather than early-prefix weighting |
| `guard_r16` | Tail arm plus zero-correction targets and 4× weight on correct student trajectories | Exploratory protected-behavior compensation |

`r34` and `r13` are rerun controls, not new methods. All nine physically valid
challengers get **both n=100 and n=560**, even after a weak gate. No n=30
repeats, no greedy seed pseudoreplication, and no proxy-only frontier claim.

## Data and fitting contract

1. Freeze **384 existing verified training problems**, excluding available
   evaluation snapshots and the entire MATH-500 checkpoint portion. Split by
   problem: **320 train / 64 validation**, shared across all residual arms.
   Earlier training rollouts are not accidentally excluded as if they were tests.
2. Generate one R34 student response/problem using the deployment policy:
   greedy, rp1.20, 32,768 tokens. Pair each with its original verified trace.
3. Replay gold and student trajectories through both the retained BF16 teacher
   and the physically restored R34 student. Capture all **168 quantized body
   linears** at first, middle and final response positions. Up to 768 sequences
   and 2,304 positions/model; cache input vectors, not full-vocabulary logits.
4. Preserve the **entire preceding context** with native Qwen recurrent/KV
   caches. A 1,536-token real-model parity audit checks every captured linear
   and final logits. If cached chunk replay is incompatible, use complete
   sequence forwards. Never silently turn a 32k failure into an 8k prefix or
   reset context at the tail. Whole records over the explicit 40k context cap
   are excluded and counted, not cropped.
5. For each linear, solve weighted rank-16 ridge regression with relative
   ridge .01. Use a bounded randomized SVD (rank+8, four power iterations)
   after sample-space eigendecomposition. No teacher/student gradient training.
   Local control target is `(W_teacher-W_student) X_student`; paired target is
   `W_teacher X_teacher - W_student X_student`.
6. Choose per-module correction strength from **0, .125, .25, .5, 1** using
   held-out training-problem positions. Evaluate the actual BF16 merged weight,
   not ideal factor arithmetic. Record zero-strength modules and changed-weight
   counts. This is a diagnostic/regularization choice, never benchmark fitting.
7. Correct-student anchors come from training-rollout correctness only. Report
   failed train/validation counts and flag fewer than 16 failed training
   rollouts as an underpowered protection test. This is **not** a large stochastic
   preference pool and does not close DPO/SimPO/OXA/RecoverLoRA/TrajFusion.

AutoRound separately uses 128 train-only sequences of 2,048 tokens, batch 4 ×
accumulation 2, symmetric W4/group128, BF16 scales, algorithm extension enabled,
quantized-input reconstruction and disabled torch.compile. Its calibration
subset differs from R34's seed-0 GPTQ set; **AR RTN vs AR 200**, not AR vs R34
alone, isolates learned rounding. Attention, embeddings and protected tensors
in its submitted payload are copied from R34. All 168 tuned grids must be
captured exactly; signed scales are supported, skipped BF16 fallbacks rejected.

Calibration uses Qwen's native text wrapper over the **same** language-model
and head objects; deployment keeps the existing conditional-generation config.
A version-specific adapter preserves binary mask values and adds the causal
dimension when AutoRound reuses GDN inputs at a full-attention block. Binary
float masks also avoid optimized RTN dropping integer mask-cache entries.
These integration details are tested on a tiny real Qwen3.5 hybrid model;
they do not replace AutoRound's optimization algorithm.

## Physical accounting

The explicit ceiling remains **1,863,965,619 bytes** from the R34 interpretation
of the official original BF16 weight-file size. TA acceptance is still not
established. R35 charges the payload **plus its required retained-ID sidecar**;
residual arms additionally charge every adapter file. No BF16 base weights,
training caches, or external teacher are needed at inference. The BF16 teacher
is used only to construct the artifact.

Vocabulary builds first reproduce R34's W4 embedding fake-quantize→pack path
exactly. Every nonembedding entry is hash-identical before/after; predictor is
unchanged. The nested 30k set adds IDs deterministically from R13's retained
set and need not equal R13's full 30k set. AutoRound codes are not RTN-packed
again. Every completed physical stream is reopened and hashed before evaluation.
Size rejection is reported distinctly from accuracy failure.

Corrections use the existing base-plus-PEFT representation and safe BF16 merge,
with all 168 rank-16 modules stored and charged, including zero-strength ones.
PEFT 0.18 upcasts loaded factors to FP32; fitting therefore validates that exact
FP32 product → BF16 delta → BF16 addition path, with TF32 disabled for the merge.
Track-2 potential is a mixed-W4 kernel plus a low-rank GEMM correction; this
round measures neither CUDA speedup nor compressed peak runtime memory.

## Confirmation and nomination

All 11 models receive the reused gate/checkpoint. Then select one challenger by
checkpoint accuracy, parse, truncation, token count, lexical order; freeze its
identity and raw evidence hashes **before** confirmation. Compare that challenger,
R34 and R13 on:

- **280 project-disjoint MATH test problems**, 40/subject, frozen before fitting.
  Source: `EleutherAI/hendrycks_math` revision
  `21a5633873b6a120296cce3e2df9d5550074f4a3`; exclude training problems, MATH-500,
  available old snapshot prompts and raw records containing prompts.
  This is not claimed pretraining-clean and does not establish new AIME/HMMT performance.
- The existing **60-problem 65,536-token termination diagnostic**. It overlaps
  old development data and is not a second independent holdout.

A checkpoint high alone is provisional. Require a positive matched comparison
and corroborating confirmation before promotion; report exact paired flips and
uncertainty, not just a new maximum. Multiple comparisons and development reuse
prevent interpreting unadjusted checkpoint p-values as independent proof.

## Run and resume on Pandu

```bash
cd ~/projects/eai-math-kislay
git pull --ff-only
conda activate eai
unset CUDA_VISIBLE_DEVICES
./scripts/run_round34.sh --finalize-only
./scripts/setup_round35.sh && ./scripts/run_round35.sh 2,3 data/traces.jsonl
```

Round-34 finalization is CPU-only and optional if already done; no R34 GPU work
is rerun. Setup preserves the verified core and installs only the hash-pinned
AutoRound wheel with `--no-deps`. No separate environment is needed.
Setup also runs offline tiny-Qwen optimized-RTN and learned-rounding checks,
native text-view/cache parity, and actual PEFT file/load/merge parity.
It checks the retained source tokenizer as well. The runner's `--check-only`
preflight skips package installation but repeats these behavioral checks;
a failed standalone setup can no longer be bypassed by starting the runner.

Resume after interruption with the **same Round-35 command**. Physical GPU IDs
may change, but GPU count and frozen inputs/settings may not. A process lock
prevents simultaneous runners; interruption terminates only this run's process
groups. Captures checkpoint every 24 trajectories; residual fitting checkpoints
each matrix. Completed physical builds and complete generation suites are reused.
An interrupted generation suite is rerun with the same sharding contract.

### Live interruption and repair — 2026-08-31

The supplied Pandu log reached **5/56 completed stages** in 15m17s. Both R34
rollout shards merged successfully: 384 training examples, `.977` accuracy,
`1.000` parse, `.008` truncation, and 4,810 mean generated tokens. These are
**training rollouts, not held-out performance or a new frontier**. No R35
challenger has been evaluated in this log.

The next stage, `trajectories`, stopped with `BatchEncoding + list`.
Transformers 5.14 returns a mapping-backed `BatchEncoding` from the tokenized
chat template; it is not a `dict`, so the old type check missed it. The repair
extracts and validates exact token IDs from mappings/lists/single-sequence
tensors. It neither retokenizes differently nor truncates full responses.
Malformed/multiple sequences fail explicitly; empty responses retain the
existing exclusion rule. Saved rollouts and frozen snapshots remain reusable.

The earlier setup error was independent: the CPU tiny-model test selected an
installed GPU-only FLA kernel. The smoke test now scopes native Torch fallback
selection to its disposable CPU model, including fused norm and convolution.
Production CUDA capture, AutoRound and vLLM workers retain their normal kernel
selection. No dependency upgrade, retained-weight change, or experimental
contract change is required.

Resume this interruption with:

```bash
cd ~/projects/eai-math-kislay
conda activate eai
unset CUDA_VISIBLE_DEVICES
git pull --ff-only && ./scripts/run_round35.sh 2,3 data/traces.jsonl
```

The runner rechecks setup and verifies completed evidence, skips the completed
rollout generation, and retries trajectory preparation before capture/builds.
Do not delete `data/r35`, the saved rollout files, or `.work/r35`.
`--retry-failed` is not needed here: this interruption preceded candidate builds.

Build incompatibilities are explicitly logged as `BUILD_ERROR`, independent
arms continue, and final status becomes `COMPLETE_WITH_BUILD_ERRORS` rather than
pretending the method failed at zero accuracy. `--retry-failed` is permitted
only before nomination; after confirmation, do not change selection silently.

There are **56 stages** and up to **29 generation jobs / 8,664 problem-generations**
(including 384 train rollouts; tier overlaps are intentional, not new independent
examples). vLLM uses **92%** of each supplied GPU; builds/fits run one arm/GPU,
and teacher/student capture runs concurrently with two GPUs. With one GPU,
those tasks run sequentially. Packing and disk restoration are CPU/I/O work and
will not keep GPUs busy continuously. There is no artificial 50% cap and no
claim that allocating VRAM equals useful compute.

Planning estimate on two RTX 6000 Ada GPUs: **roughly 18–36 hours**, potentially
longer if weak candidates consume the full token cap, or complete-sequence
capture fallback is required. The initial weighted ETA is conservative, not a
benchmark promise.
Progress prints at stage boundaries and every **30 minutes** during a task;
detailed module/capture progress is in stage logs.

After completion:

```bash
python scripts/143_collect_round35.py | tee experiments/rounds/r35_paired_state_frontier/final-evidence.txt
```

Paste that evidence. `failure-examples.json` contains all paired gained/lost
problem texts, answer targets and response excerpts. `live-summary.json`
includes physical, capture, fit and per-source diagnostics. Dense R35 restores
are automatically deleted after completed reporting; physical candidates,
small adapters, capture caches and all evidence remain until analysis. Frozen
older frontiers and submission repositories are never changed by this round.

## Local validation boundary

CPU unit tests cover the ridge solution, rank/zero cases, exact signed-scale
grid capture, full-context chunking, snapshot immutability, raw-evidence checks,
and cleanup boundaries. An actual pinned AutoRound tiny-model smoke test checks
both library-to-artifact paths with Transformers 5.14.1 and PEFT 0.18.0,
isolated from the local installed packages. These are CPU checks with local
Torch 2.8, not a claim to have tested Pandu's Torch 2.10 CUDA kernels.
Pandu GPU performance/accuracy cannot be verified
on the local Mac; no Round-35 result is fabricated from these tests.

Pre-push validation: the full local suite passed **241 tests** (21 R35 tests),
plus both real tiny-Qwen AutoRound paths, exact PEFT restore/merge, Python/shell
syntax and lint checks. The workspace audit found zero broken local Markdown
links. Setup repeats the tiny-model checks in Pandu's actual environment.

After the live-interruption repair, **270 local tests pass**, including 50 R35
tests. The 50 R35 tests also pass with the isolated pinned Transformers 5.14.1,
AutoRound 0.14.2 and PEFT 0.18.0 libraries. Real tiny-Qwen RTN and two-iteration
rounding both pass with optional GPU-only kernel callables simulated as
installed; the CPU fallback scope restores those callables afterwards.
Regression coverage exercises actual `BatchEncoding` inputs, complete 32k
tails, unchanged trajectory-resume hashes, reuse of completed rollout evidence,
and failure propagation through the real setup shell's `--check-only` mode.
These remain CPU tests, not a claim of full-size Pandu CUDA validation.
