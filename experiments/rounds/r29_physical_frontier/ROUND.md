# Round 29 — post-exhaustion physical frontier

Status: **COMPLETE — 78/78 stages; no Bucket-B frontier**

Round 29 is the first campaign after the known local/PTQ tree and fixed-grid
QAD branch were frozen. It does not tune the R13 grid. It changes the physical
representation in three independent ways—block texture coding, structured
sparsity, and coupled width removal—and tests a fourth, lossless, storage axis.

## Physical roster

All eight lossy arms begin with the immutable R13 artifact for embeddings,
attention, GDN and protected tensors. Only the MLP representation changes.
Every candidate is packed, losslessly compressed, measured from disk, restored
to an ordinary BF16 Hugging Face checkpoint, and rejected before generation if
it reaches the historical 1,682,400,000-byte Bucket-B ceiling.

| family | arms | physical representation | changed premise |
|---|---|---|---|
| 128-bit block texture | `astc20`, `astc50` | selected MLP matrices use 36 weights per 128-bit block: two signed 10-bit endpoints plus 36 three-bit interpolation indices | spatially coupled endpoints may spend the R13 margin better than another scalar bit |
| SLiM | `slim_r8`, `slim_r32` | every MLP is activation-guided 2:4 W4 with packed three-bit pair selectors, packed nibbles, FP16 scales and a charged BF16 low-rank residual | semi-structured zeros can fund a function-recovery subspace and a Sparse-Marlin-like kernel |
| PATCH-style hybrid | `patch_r8`, `patch_r32` | 64×128 tiles choose dense W4 or 2:4 W4; the best 20% are dense and the rest sparse, followed by a charged low-rank residual | sparsity should be a learned local allocation, not a global 50% decree |
| coupled width | `width_k7296`, `width_k6912` | each layer retains one activation-ranked SwiGLU channel set across gate/up rows and down columns, stored at W4 | removing a coherent intermediate channel is different from independently zeroing weights |

The block codec is an exact project-native 3.56-bpw format inspired by ASTC;
it is not claimed to be a hardware-ASTC-compatible bitstream. The SLiM/PATCH
streams express real 2:4 masks but Round 29 restores them to BF16 for the common
evaluator. CUDA acceleration is a credible downstream implementation path, not
a benchmark claim in this round.

In parallel, a compiled C++ byte-rANS codec divides the serialized R13 payload
into independent 1 MiB tiles, stores a normalized 12-bit frequency table per
tile, decodes the entire file, and requires an identical SHA-256. Its disk size
is compared directly with the retained whole-file zlib artifact. Since it is
lossless, it never consumes generation compute or makes an accuracy claim.

## Why this is new territory

Earlier rounds varied scalar precision, allocation signals, low-rank adapters,
fixed transforms, local codebooks and fixed-grid optimizers. Round 29 instead
changes the decoder algebra:

1. two shared endpoints reconstruct a 36-weight block;
2. an N:M sparse matrix and a low-rank matrix execute as separate terms;
3. sparsity type is selected per compute tile under a fixed rate;
4. one coupled SwiGLU channel set is removed across all three projections; and
5. the exact integer stream receives a tile-independent entropy decoder.

These are not combinations of the dead QAD estimator/seed branch. SLiM ranks 8
and 32 provide the predeclared depth axis; PATCH provides the adaptive-sparsity
breadth axis; ASTC budgets isolate partial versus near-ceiling reinvestment;
width 7296 versus 6912 measures quality against stronger structural removal.

## Measurement and promotion

The suite uses all supplied GPUs. One full-model artifact builder occupies each
GPU during construction; generation shards examples across all GPUs with 0.92
vLLM memory utilization. It is fully resumable at artifact and evaluation
boundaries and reports progress only every 30 minutes by default.

The frozen funnel is:

1. same-invocation R13 n=30 control;
2. every size-valid artifact at n=30;
3. four coherent candidates receive two independent n=100 runs;
4. the top two receive two n=560 checkpoint runs alongside two R13 controls;
5. the repeated winner alone receives the independent 65k termination set.

Selection uses 32k, temperature zero and repetition penalty 1.20. The 65k arm
is diagnostic only and cannot change the checkpoint winner. Two seeds are used
at repeated tiers, and the collector retains accuracy, parse, truncation and
mean generation length rather than ranking on accuracy alone.

## Falsifiers

- A proxy gain is irrelevant if the real artifact is outside Bucket B.
- An artifact that cannot restore every text tensor exactly once is invalid.
- ASTC endpoint/index overhead, sparse selectors, scales, low-rank factors,
  retained channel ids, rANS tables and tile headers are all charged.
- A sparse arm with strong local RMSE but incoherent n=30 generation dies.
- Small n=100 differences do not establish a frontier; only the repeated n=560
  comparison against same-invocation R13 can promote a model.
- Tile-rANS must beat zlib in actual bytes and round-trip the serialized artifact
  byte-for-byte; an entropy estimate is not evidence.

Primary method lineage: [Apple block texture compression](https://machinelearning.apple.com/research/apple-foundation-models-2025-updates),
[SLiM](https://github.com/Paramathic/slim),
[PATCH](https://github.com/Paramathic/patch),
[Sparse-Marlin](https://github.com/IST-DASLab/Sparse-Marlin), and
[group-aware hybrid pruning](https://arxiv.org/abs/2504.11409).

## Result

The suite completed all 78 stages in 12h58m on one RTX 6000 Ada. Seven of
eight artifacts fit the conservative Bucket-B ceiling; `astc50` missed it by
12,902,838 bytes and was rejected before generation. Every valid artifact
restored successfully and the collector reported no diagnostics.

| family | decisive physical result | generation verdict |
|---|---|---|
| ASTC-like | `astc20` = 1,652,903,828 bytes; 15 MLP tensors changed | nearly neutral but not a frontier: 966/1120 versus R13 968/1120, with 74 versus 63 truncations |
| SLiM 2:4 | rank 8/32 = 1.549/1.600 GB | incoherent at n=30: 1/30 and 0/30 correct |
| PATCH hybrid | rank 8/32 = 1.570/1.621 GB | rank 32 improves to 6/30 but remains incoherent; no promotion |
| coupled width | 7296/6912 = 1.594/1.552 GB | coherent, but 7296 loses 50 answers at repeated n=560; stronger removal is worse at n=100 |
| tile-rANS | exact 1 MiB-tile decode | 1,627,506,928 bytes, 1,025,138 bytes larger than source zlib |

The funnel's `n560: astc20` label is candidate-only. It does not supersede the
matched R13 control. R13 pooled `.8643` accuracy, `.9536` parse and `.0563`
truncation; ASTC pooled `.8625`, `.9509` and `.0661`. The 65k ASTC diagnostic
also remains fragile at `.400` accuracy and `.283` truncation, although there
is no same-invocation 65k R13 control for a causal delta.

The sparse result is a warning against using local tensor RMSE as a promotion
metric: rank-32 lowers RMSE relative to rank-8 in both sparse families without
restoring coherent generation. Coupled pruning is the only useful precursor:
it preserves a functioning model while freeing 88.7 MB at width 7296. Its next
test must spend those bytes on behavioral distillation or a trained recovery
path. Another width-only sweep is not justified.

Authoritative machine-readable evidence is frozen in `archived-summary.json`;
the research decision is frozen in `../../../docs/checkpoints/CHECKPOINT-11.md`.
