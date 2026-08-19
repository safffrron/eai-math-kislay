# Round 21 — frozen-grid recovery and adaptive W4 codebooks

Status: **COMPLETE** — 38/38 stages, six physical n=560 grid artifacts, two
physically size-rejected codebook artifacts, 14h00m on one RTX 6000 Ada.

## Final result

Round 21 moves no frontier. Deterministic nearest-grid projection is closed:
the best rows are `grid_all_a10` and `grid_all_a20` at `.870`, below the
Round-18 `.896` incumbent. At 4× correction strength, MLP changes **zero** of
2.265B codes and GDN changes only 103 of 1.007B; 2.114M of 2.114M effective
changes land in W8 full attention. The learned correction is smaller than the
coarse body quantization steps and nearest rounding erases it.

| candidate | bytes | acc | trunc | changed codes | p vs R18 |
|---|---:|---:|---:|---:|---:|
| `grid_all_a05` | 1,626,474,477 | .857 | .059 | 230 | **.0026** |
| `grid_all_a10` | 1,626,474,656 | **.870** | .050 | 5,789 | **.0489** |
| `grid_all_a20` | 1,626,474,567 | **.870** | .052 | 132,051 | .0627 |
| `grid_all_a40` | 1,626,474,491 | .863 | .061 | 2,114,236 | **.0127** |
| `grid_attention_a20` | 1,626,474,603 | .857 | .062 | 132,051 | **.0046** |
| `grid_gdn_a20` | 1,626,474,055 | .843 | .079 | **0** | **.0004** |

`grid_gdn_a20` is an important exact no-change control: it alters no code and
therefore restores the R13 body bit-for-bit, yet scores `.843` versus R13's
historical `.879`. Likewise, `grid_all_a20` and `grid_attention_a20` have the
same changed codes but differ by 1.3 points. This directly exposes material
generation-run variance. The grid family is still rejected because no row
beats `.896`, but paired p-values against historical runs cannot be read as
pure causal weight effects.

The adaptive-codebook branch remains open for a changed physical path. Its
explicit codebooks cost only 4,608 bytes, and activation-aware fitting reduces
GDN weighted MSE by **41.19%** versus **25.36%** for weight-only fitting.
However, adaptive indices are less zlib-compressible: the artifacts become
1,692,627,135 and 1,692,486,804 bytes, missing Bucket B by 10.23/10.09 MB.
This is a useful correction to nominal accounting—zero selector bytes do not
mean zero physical entropy cost. Round 22 must make this model in-band before
generation through a stronger lossless codec or partial component selection.

## Why this round

Rounds 18–20 establish a narrow limit: grouped-JSD LoRA can improve the frozen
physical body, but rank, cached-logit fidelity, checkpoint timing, fixed tail
weighting and target-family allocation do not deepen that gain. The next round
must alter the compressed representation rather than tune the adapter.

Round 21 asks two independent questions:

1. Can the proven Round-18 correction be absorbed into the existing integer
   streams, eliminating all adapter bytes while retaining any accuracy gain?
2. Is the GDN's W4 error caused by its fixed affine grid, and can two tiny
   learned scalar codebooks reduce it at essentially unchanged storage?

## Branch 1 — frozen-grid correction projection

The exact Round-18 `.896` adapter is merged into the restored R13 body once.
For every selected matrix, the merged weight is interpolated from the physical
base, then snapped to the **original scales, zero points and bit widths**. Only
packed integer codes may change. The output artifact contains no LoRA tensors.

| candidate | interpolation | projected components | purpose |
|---|---:|---|---|
| `grid_all_a05` | 0.5× | MLP + GDN + full attention | conservative code flips |
| `grid_all_a10` | 1× | MLP + GDN + full attention | direct absorption of the learned correction |
| `grid_all_a20` | 2× | MLP + GDN + full attention | cross coarse code thresholds |
| `grid_all_a40` | 4× | MLP + GDN + full attention | high-change boundary/control |
| `grid_attention_a20` | 2× | GDN + full attention | follow Round-20's termination/structure hint |
| `grid_gdn_a20` | 2× | GDN only | isolate recurrent correction |

The alpha ladder is necessary because low-rank deltas can be smaller than half
one W3/W4 quantization step. Code-change fraction, component counts, projection
RMSE and actual zlib bytes are reported. A candidate with zero changed codes is
an exact identity control, not an experiment success.

This premise differs from Round 16's failed merge-then-GPTQ path: no Hessian,
scale, zero-point, group ordering or calibration seed is recomputed. It is a
projected update on a frozen discrete grid using the already validated soft-
teacher correction.

## Branch 2 — dual adaptive W4 codebooks

[AAAC](https://arxiv.org/abs/2605.08692) replaces a fixed W4 scalar grid with
two learned 16-value codebooks and stores each group's choice in the unused sign
bit of its positive scale. Round 21 implements that physical representation for
Qwen3.5's W4 GDN projections:

- four-bit packed indices remain four-bit indices;
- every group retains one FP16 scale;
- the scale sign selects codebook 0 or 1 with zero selector bytes;
- two FP16 codebooks add exactly 64 bytes per replaced matrix;
- the physical zlib stream, codebooks and scales are all charged.

| candidate | codebook objective | causal role |
|---|---|---|
| `aaac_gdn_activation` | input-second-moment weighted error | primary activation-aware method |
| `aaac_gdn_weight` | ordinary weight MSE | matched control isolating activation awareness |

The codebooks are fitted from the dense short2500 source, not from already
rounded GPTQ values. Each group alternates codebook selection, nearest-centroid
indices, weighted least-squares scale updates, and scalar centroid updates. A
64-trace sequence-activation cache is shared by both variants. The report
compares physical reconstruction error directly with the canonical GPTQ W4
GDN before any generation is run.

## Physical and statistical contract

1. Every output is a standalone zlib-coded artifact below 1,682,400,000 bytes.
2. Grid projection preserves every scale, zero point, bit width, vocabulary row
   and predictor; reports must account for every changed integer code.
3. Adaptive codebooks must decode deterministically from packed indices,
   signed scales and charged FP16 codebooks; at least 20 W4 GDN matrices must be
   replaced.
4. Every artifact is restored through the ordinary submitted BF16 path.
5. Funnel: n=30 ≥.70, n=100 ≥.80, then n=560.
6. Promotion requires physical n=560 accuracy above Round-18 `.896`; paired
   flips are reported against the exact Round-18 generations.
7. Only a new frontier artifact is retained. Reproducible losers, restores and
   the activation cache are deleted after evidence collection.

Proxy error cannot promote a model. Round 19 showed that monotonic precision
can reduce generation accuracy, and Round 20 showed that lower held-out JSD can
select a worse structure. Code changes, MSE and entropy are mechanism evidence;
the checkpoint evaluation remains the decision.

## Progress and run

The suite has 38 resumable stages and a ten-minute heartbeat. Grid-family and
codebook-family builds are atomic: a partial family is deleted and rebuilt,
while completed evaluations are never repeated. Expected runtime is roughly
12–24 hours on two RTX 6000 Ada GPUs, with AAAC fitting as the largest unknown.

```bash
git pull
./scripts/setup_round21.sh
./scripts/run_round21.sh 2,3 data/traces.jsonl
python scripts/63_collect_round21.py
```

Three GPUs (`2,3,4`) may be supplied. Artifact construction uses the first GPU;
evaluation shards across all listed GPUs.
