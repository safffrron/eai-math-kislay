# Round 15 — robust allocation and reasoning-aware B recovery

**Status:** complete — all 10 candidates reached n=560

**Command:** `./scripts/run_round15.sh 2,3 data/traces.jsonl`

**Scale:** 10 quality candidates: six Bucket-C allocation arms and four
Bucket-B recovery arms. Four activation captures and two deterministic cache
merges are supporting measurements rather than scored candidates.

## Final result

Round 15 confirms the Bucket-C mechanism but rejects both attempted extensions.
The two independent 96-trace, row-block-64 allocations score **.930** and
**.927**, bracketing Round 14's .929 within roughly two problems. Block-local
activation allocation at scale 64 is therefore reproducible across trace
samples. The .930 seed-1501 model is the new expanded frontier by one problem,
not a statistically meaningful leap over .929.

Equal-averaging the two fields regresses to .920. On that consensus field,
blocks 32 and 128 both score .918; more traces neither rescue finer allocation
nor simplify to broader blocks. The first/last-completion boundary blend falls
further to .912. The safe conclusion is specific: independent full-sequence
activation fields support block 64, while raw moment averaging and positional
blending are rejected. We cannot infer from these six runs that larger
calibration sets are generally harmful—the allocation is discrete and the
train/evaluation distributions may differ—but “more moments” is not a free
improvement.

Bucket B does not move. Uniform and tail hard-target adaptation tie at .841;
early scores .832 and boundary .838, all far below the physical .879 frontier.
The loss profiles move failure modes without recovering total correctness:
tail has the best accuracy when finished (.955) but the worst truncation (.120),
whereas boundary has the best truncation (.093) but the weakest conditional
accuracy (.921). All four also parse less and generate more than the .879 base.

This B result has one important causal limitation. Every adapted arm was
re-GPTQ-calibrated with seed 1505, whereas the Round-13 frontier used the
default seed 0; Round 15 did not include an untrained seed-1505 re-GPTQ control.
The regression is therefore adaptation **plus** calibration-seed change, not a
clean estimate of adaptation alone. The approximately 3.25 MB increase in each
physical artifact shows the learned/recalibrated code streams changed, but does
not identify which stage caused the accuracy loss. Round 16 must isolate that
before paying for soft distillation.

## Final evidence

| candidate | band | bytes | n | accuracy | parse | truncation | mean tokens | acc\|finished |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `c_seq_seed1501_b64` | C | 3,349,982,464 | 560 | **.930** | .954 | .048 | 7,589 | .977 |
| `c_seq_seed1502_b64` | C | 3,349,998,848 | 560 | .927 | .955 | .052 | 7,833 | .976 |
| `c_seq_consensus_b64` | C | 3,349,998,848 | 560 | .920 | .948 | .059 | 7,867 | .975 |
| `c_seq_consensus_b32` | C | 3,349,991,936 | 560 | .918 | .948 | .055 | 7,703 | .972 |
| `c_seq_consensus_b128` | C | 3,349,940,864 | 560 | .918 | .959 | .046 | 7,488 | .963 |
| `c_boundary_blend_b64` | C | 3,349,998,848 | 560 | .912 | .954 | .050 | 7,591 | .961 |
| `b_qadapt_uniform` | B | 1,629,752,242 | 560 | .841 | .905 | .109 | 8,940 | .936 |
| `b_qadapt_early` | B | 1,629,741,078 | 560 | .832 | .905 | .114 | 8,961 | .929 |
| `b_qadapt_tail` | B | 1,629,736,595 | 560 | .841 | .896 | .120 | 9,392 | .955 |
| `b_qadapt_boundary` | B | 1,629,745,876 | 560 | .838 | .914 | .093 | 8,547 | .921 |

The six sensitivity caches cover 248 Linear modules. The sequence fields saw
318,764 and 296,565 positions; head and tail each saw 32,768. All GPTQ exports
captured 168 modules with exact-code error zero. The `fallback` diagnostic hits
are serialized JSON fields, not runtime fallbacks. Four Accelerate warnings
report untied restored weights but did not affect loading, exact-code capture,
packing, restoration, or completion. There were no tracebacks or aborts.

## Decisions

1. Adopt row block 64 as the validated C allocation scale.
2. Treat seed1501 .930 as the expanded candidate, but do not claim a meaningful
   accuracy improvement over Round 14 .929 without paired flips.
3. Reject equal-moment consensus, block 32/128 on that field, and the boundary
   activation blend.
4. Keep Round-13 physical B at .879; delete/rebuild Round-15 B artifacts only as
   diagnostics, not candidates.
5. Close position-weighted hard-target adaptation under the tested 15-step
   LoRA/re-GPTQ premise.
6. Before soft QAT, run a no-update re-GPTQ seed control and measure the adapted
   BF16 model both before and after packing.
7. Physicalize the seed1501 C allocation through an exact-code path. The Week-1
   physical block64 scored .914 versus .929 expanded, so expanded .930 is not a
   submission improvement until code/scale equivalence and physical n=560 pass.

**Expected duration:** approximately 100–240 hours on two RTX 6000 Ada GPUs.
Long 32k generation is the largest uncertainty. Construction/training uses the
first GPU; the two independent sensitivity captures run concurrently on the
first two GPUs; evaluation is sharded over every supplied GPU. A third GPU can
shorten evaluation but does not accelerate a single GPTQ or LoRA build.

## Decision entering Week 2

Round 14 moved C from .923 to .929 with 64-row local allocation, but the gain
is only three to four problems at n=560 and came from one 32-trace sensitivity
sample. The mechanism needs replication before another fine-grained search.
Round 13's physical W3/W4/W8 B artifact remains .879; Round 14 showed that more
input rows and W9 attention do not help. B therefore needs behavioral recovery,
not another capacity sweep.

Bucket A is deliberately paused. Rounds 10–14 tested sharing, low-rank deltas,
scalar ternary/binary, sparse residuals, vector codebooks, ordinary LoRA,
Hadamard/sigma-delta/SRR, and learned GSQ. Every in-band candidate remained
0/12. Round 15 spends its overnight budget on live frontiers instead of
repeating a cold-start premise. A reopens only after a global four-level
teacher-distillation implementation can produce a nonzero precursor.

## Research basis and what is implemented

The design follows four current findings:

1. [Reasoning-QAT](https://arxiv.org/abs/2601.14888) reports that a PTQ
   initialization, knowledge-distillation objectives, and domain-aligned
   calibration/training improve low-bit reasoning recovery.
2. [Quantization Meets Reasoning](https://arxiv.org/abs/2505.11574) finds that
   quantized math failures often begin at an early method/execution step and
   advocates locating and repairing the earliest failure frontier.
3. [Quantization Inflates Reasoning](https://arxiv.org/abs/2606.25519) reports
   longer and more repetitive chains after INT3/INT4 PTQ, with QAT more
   promising than decoding-only mitigation.
4. [ReQAT](https://arxiv.org/abs/2606.15682) reports that reasoning degradation
   concentrates at precise token decisions and uses trace-aligned training.

Round 15 implements a conservative version compatible with the verified
single environment. It does **not** claim full fake-quant QAT or soft-logit
distillation. Each B arm starts from the BF16 reconstruction of the actual
physical W3/W4/W8 artifact, performs completion-only LoRA sequence adaptation
on the 229 shortest verified correct traces, merges the adapter, then reruns
domain-aligned GPTQ and physical packing. This is quantized-source hard-target
adaptation. It directly tests the PTQ-initialization and reasoning-position
hypotheses without installing a new training runtime.

## Phase 1 — sensitivity robustness and boundary fields

All sensitivity comes from verified MATH-train traces, never gate/checkpoint
examples.

| cache | sample | captured positions | role |
|---|---:|---|---|
| `seq_seed1501` | 96 | full prompt + completion | independent replicate A |
| `seq_seed1502` | 96 | full prompt + completion | independent replicate B |
| `seq_consensus` | 192 | equal average of the two fields | lower-variance allocation |
| `head_seed1503` | 64 | first 512 completion tokens | early-failure proxy |
| `tail_seed1504` | 64 | final 512 visible completion tokens | answer/termination proxy |
| `boundary_blend` | 320 source traces | 50% consensus + 25% head + 25% tail | reasoning-boundary field |

The two 96-trace captures run in parallel on two supplied GPUs, followed by the
head/tail pair. Every cache records the selection seed/hash, position region,
captured positions, module count, and physical file size. Cache merging checks
model identity, module keys, and tensor shapes before averaging.

## Phase 2 — six Bucket-C candidates

Every arm uses the same short2500 source, 3,350,000,000-byte experimental
budget, group size 128, and component choices as Round 14. Only the sensitivity
field or output-row granularity changes.

| candidate | sensitivity | block | question |
|---|---|---:|---|
| `c_seq_seed1501_b64` | replicate A | 64 | does the frontier reproduce? |
| `c_seq_seed1502_b64` | replicate B | 64 | is it stable to trace selection? |
| `c_seq_consensus_b64` | average A/B | 64 | does variance reduction improve allocation? |
| `c_seq_consensus_b32` | average A/B | 32 | did block16 fail only because 32 traces were noisy? |
| `c_seq_consensus_b128` | average A/B | 128 | is Round-14's optimum actually broader? |
| `c_boundary_blend_b64` | full/head/tail blend | 64 | do reasoning boundaries deserve different bits? |

The promotion funnel is n=30 (.80) → n=100 (.90) → n=560. Expanded C models
are deleted after evaluation even if they win; source plus sensitivity cache
and allocation report reproduce them. The decision is not merely the highest
unpaired score: seed agreement and whether consensus/boundary allocation beats
the .929 frontier matter.

## Phase 3 — four physical Bucket-B candidates

The base is the retained Round-13 physical artifact: GPTQ-GAR W3 MLP/W4 GDN/W8
full attention and embedding, short2500, 30k output rows, token-string
prediction, and zlib. Every arm uses the same one-epoch, rank-16/alpha-32 LoRA,
learning rate 2e-5, 4,096 training length, 512-token focus window, and 2× focus
weight. Training masks both labels and the softmax denominator to the artifact's
30k output vocabulary.

| candidate | completion loss | purpose |
|---|---|---|
| `b_qadapt_uniform` | uniform | matched quantized-source control |
| `b_qadapt_early` | first 512 tokens ×2 | protect the first cascading decision |
| `b_qadapt_tail` | last 512 tokens ×2 | protect answer formation and stopping |
| `b_qadapt_boundary` | first and last ×2 | combined early/termination proxy |

After adaptation, each model is independently prequantized, recalibrated with
128 domain traces, physically packed, size-validated, restored, and evaluated.
This deliberately includes requantization: evaluating the merged BF16 LoRA
model would not answer whether the improvement survives the submission format.
B follows n=30 (.70) → n=100 (.82) → n=560. Only physical artifacts matching
or exceeding the .879 frontier are retained.

## Interpretation matrix

- Both seed-64 rows near .929: Round 14's local-allocation result is robust.
- Seeds disagree but consensus wins: sensitivity variance, not block width,
  limited Round 14.
- Block32 beats 64 with consensus: finer locality needed more calibration.
- Block128 matches/beats 64: simplify the future physical selector.
- Boundary C wins: position-conditioned rate–distortion is a real new lever.
- Uniform B improves: simply adapting from the quantized behavior is enough.
- Early beats uniform: first-error-frontier training should be deepened with
  explicit teacher/student divergence localization in Round 16.
- Tail beats uniform: token inflation/termination needs a dedicated objective.
- All B arms fail to beat .879: hard-target LoRA is insufficient; Round 16
  needs soft teacher distributions (JSD/KL) or on-policy quantized traces.

## Storage and resumption

- Minimum/recommended free disk: 55/90 GB.
- Stable state lives in `.work/r15`; rerunning the same command skips completed
  captures, candidates, and evaluations.
- Peak storage is bounded by one B training model, one prequantized model, one
  GPTQ checkpoint, one restore, and the retained base—not all four arms.
- Expanded C models, B restores, training outputs, GPTQ intermediates, and
  sub-frontier B artifacts are deleted automatically.
- The compact sensitivity caches, reports, evaluation results, and any physical
  B artifact at or above .879 remain.

## What to paste

The runner prints the final evidence block. It can be regenerated with:

```bash
python scripts/48_collect_round15.py
```

Paste the entire output, including `DIAGNOSTICS`. Also paste `df -h .` and
`nvidia-smi` only if the runner stops unexpectedly.
