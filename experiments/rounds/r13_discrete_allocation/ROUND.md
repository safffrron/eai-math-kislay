# Round 13 — discrete allocation independent portfolio

**Status:** initial runner built; do not start concurrently with Round 12

**Command:** `./scripts/run_round13.sh 2,3 data/traces.jsonl`

**Expected duration:** roughly 30–100 hours, promotion dependent

## Question

Can we improve each band without inheriting a Round-12 winner by changing
**where distortion is measured and where bytes are spent**?

Round 13 is deliberately independent of learned brevity, Paro, gauge fixing,
Hadamard coding, token-string prediction, and ordinary post-projection LoRA.
It uses the original Qwen3.5-4B teacher and the validated GPTQ body.

## Candidate matrix

| candidate | bucket | changed mechanism | minimum funnel |
|---|---|---|---|
| `adaptive_c_activation` | C | per-tensor bits ranked by train-activation distortion | n=30 |
| `adaptive_c_weight` | C | matched weight-MSE allocation control | n=30 |
| `b_asym_o30_i40_e4` | B | 30k outputs, 40k inputs; extra input rows at 4 bits | n=30 |
| `b_asym_o30_i44_e3` | B | 30k outputs, 44k inputs; extra input rows at 3 bits | n=30 |
| `a_aw_ternary` | A | diagonal-activation-weighted ternary thresholds | n=12 |
| `a_srr4` | A | rank-4 preserved MLP subspace + ternary residual | n=12 |
| `a_srr8` | A | rank-8 preserved MLP subspace + ternary residual | n=12 |

These are seven model-quality arms. C and B use n=30 → 100 → 560. A uses
n=12 → 30 → 100 → 560. The usual floors remain A .08/.20, B .55/.74 and C
.75/.88. All evaluations use 32,768 generated tokens and repetition penalty
1.20.

## Phase 1 — one train-only sensitivity cache

Thirty-two verified training traces, truncated to 2,048 tokens, are run through
the BF16 model. A forward hook reduces every text Linear input immediately to
its diagonal second moment. No token activation is retained. The cache is one
vector per Linear and is reused by A and C.

For a weight error `E = W-Q` and input diagonal `d`, the local objective is
`sum_ij d_j E_ij²`, an inexpensive approximation to expected layer-output
error. The weight-only control replaces `d` by ones.

## Phase 2 — Bucket C rate–distortion allocation

The allocator holds embedding at 4 bits, protects recurrent dynamics and tiny
parameters at BF16, and offers these per-tensor choices:

- MLP: 4/5/6/8 bits;
- GDN large projections: 5/6/8 bits;
- full attention: 8/12/16 bits.

It begins from each tensor's cheapest choice and repeatedly buys the monotone
upgrade with the largest distortion reduction per added byte, stopping below
3,350,000,000 bytes. The activation and weight objectives have identical
choices, budget, group size and evaluation; only the ranking signal changes.

This initial version allocates per tensor, not per group. Per-group water
filling remains a later refinement because it needs a physical mixed-width
packer and much larger metadata accounting.

## Phase 3 — Bucket B asymmetric vocabulary

The existing B representation ties input embeddings and output head, even
though evaluation needs more input coverage but can safely suppress rare output
IDs. Round 13 stores two sets in one physical artifact:

- the existing exact 30k rows at 8 bits and the exact 30k output allow-set;
- extra problem-first rows used only as inputs, at 4 or 3 bits.

The restored tied table contains the extra rows, but generation still masks
everything outside the 30k output set. Every extension code, BF16 scale and
original token ID is physically stored and included in `disk_bytes`.

The two endpoints spend approximately the same B headroom differently:
10k extra rows at 4 bits versus 14k at 3 bits. They directly test whether input
coverage, rather than a larger output vocabulary, explains the invalid
original-row diagnostic from Round 9.

## Phase 4 — Bucket A alternatives to ordinary LoRA

`a_aw_ternary` changes only the ternary threshold/scale objective. For each
group it minimizes activation-weighted error using the cached input moments;
codes and storage are identical to ordinary ternary.

The structured-residual candidates approximate each MLP matrix as
`Q_ternary(W-LR) + LR`. The low-rank factors are BF16 and fully charged. Rank 4
and rank 8 sit above the same ternary-MLP/binary-GDN/int3-attention base. Unlike
Round 10's inter-layer deltas, these factors preserve dominant directions
inside each individual matrix before its residual is quantized.

These remain expanded research checkpoints with exact representation
accounting; a physical SRR/ternary packer is required before any survivor can
be submitted.

## External frontier deliberately not placed in the runner

[CAT-Q](https://arxiv.org/abs/2606.26650) is the most interesting next ternary
port, but its current public BitTern release exposes model checkpoints,
inference and evaluation rather than a ready Qwen3.5 quantization path. TWLA's
released Qwen3 code assumes a Transformer architecture and separate environment.
Neither is silently installed into the verified vLLM/GPTQ environment. A port
must first handle Qwen3.5's GDN modules and pass a one-block equivalence test.

## Storage and cleanup

- The sensitivity cache is small and retained.
- B artifacts are retained only at n=560 accuracy at least .787.
- C expanded checkpoints are retained only above .905 at n=560.
- A expanded checkpoints are retained only after n=560 accuracy at least .08.
- Restores, losing checkpoints, and a temporary rebuilt GPTQ source are deleted.

The runner is resumable from summaries, artifacts, reports and the sensitivity
cache. It never deletes the established `r08_gptq_m3l3a8e8` source.

## What to paste

The runner ends with `ROUND 13 EVIDENCE`. Regenerate it with:

```bash
python scripts/32_collect_round13.py
```
