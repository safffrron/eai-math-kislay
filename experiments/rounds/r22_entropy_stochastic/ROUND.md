# Round 22 — entropy-rescued codebooks and stochastic sub-grid correction

Status: **COMPLETE** — 42/42 stages, nine physical n=560 artifacts, no
diagnostics, and no new frontier.

## Final result

Round 22 cleanly separates physical feasibility from model quality. LZMA makes
both full adaptive-codebook artifacts legal: activation-aware AAAC falls from
the Round-21 zlib size of 1,692,627,135 bytes to **1,666,741,140 bytes**, while
the restored weights remain identical. That is an infrastructure success, but
not a model success. All five AAAC rows score `.836–.861` and significantly
lose to Round-18 `.896`, despite reducing their selected local distortion by
25.36–43.27%.

| candidate | bytes | acc | trunc | acc\|fin | p vs R18 |
|---|---:|---:|---:|---:|---:|
| `aaac_act_full_lzma` | 1,666,741,140 | .852 | .073 | .919 | **.000621** |
| `aaac_weight_full_lzma` | 1,666,510,944 | .836 | .095 | .921 | **.000012** |
| `aaac_act_qkv_z_zlib` | 1,675,476,907 | .850 | .043 | .886 | **.000686** |
| `aaac_act_qkv_out_zlib` | 1,676,366,344 | .857 | .070 | .917 | **.006218** |
| `aaac_act_z_out_zlib` | 1,659,892,406 | **.861** | .064 | .914 | **.013489** |

Activation-aware full AAAC is 1.6 points above weight-only, but their paired
contrast is not significant (`p=.298`). `Z+out` is the best AAAC row despite
adapting only 503M weights, while the two 755M-weight pairs are worse. This is
weak evidence that changing recurrent QKV grids is especially hazardous, not
a new allocation rule: none of the pairwise family contrasts is significant.
The strong conclusion is broader—local activation-weighted reconstruction MSE
does not select long-chain mathematical behavior across representation
families.

Stochastic rounding does put learned changes into all three body families and
substantially outperforms Round 21's exact no-change `.843` control. Its best
artifact, gain-1 seed 2202, reaches **`.891`** without adapter bytes and is
statistically tied to R18 (`22` new-only, `25` R18-only, `p=.771`). It still
does not move the frontier, and the matched gain-1 seed 2201 scores `.871`.

| candidate | changed codes | acc | trunc | acc\|fin | p vs R18 |
|---|---:|---:|---:|---:|---:|
| `sr_all_g05_s2201` | 1,645,800 | .873 | .061 | .926 | .123731 |
| `sr_all_g10_s2201` | 3,290,955 | .871 | .064 | .931 | .081427 |
| `sr_all_g10_s2202` | 3,289,269 | **.891** | .046 | .934 | .770867 |
| `sr_all_g20_s2201` | 6,580,495 | .884 | .061 | **.941** | .401062 |

The code-change count scales almost exactly with gain, but accuracy does not.
The equal-gain two-point seed spread is larger than any gain main effect and
its paired contrast is not decisive (`p=.135`). Unbiasedness is therefore not
a useful selection criterion for one realized model. Stochastic projection is
retained as a diagnostic proof that a side adapter can be represented in the
old grid, but closed as a submission-improvement recipe unless the realized
discrete codes are trained or ranked by a generation-validated proxy.

Round-18 B `.896` remains the observed frontier; Round-13 `.879` remains the
simple robust physical base. No Round-22 artifact is retained. The next round
must freeze experimentation, create the rounds 19–22 checkpoint, and run the
weekly submission bake-off over retained B/C candidates and all official
evaluation protocols.

## Why this round

Round 21 gives unusually specific next steps:

- nearest projection erases the learned update: at 4× strength, MLP changes no
  codes and GDN changes 103 of roughly one billion;
- activation-aware adaptive codebooks reduce GDN distortion 41.19%, but their
  changed index entropy makes the zlib artifact 10.23 MB too large;
- the exact no-change control scores `.843` versus historical R13 `.879`, so
  one noisy evaluation cannot promote a proxy or a point estimate.

Round 22 therefore has one depth branch and one independent breadth branch.
It does not reopen alpha-nearest projection, LoRA rank, vocabulary expansion,
or another global precision allocation.

## Branch 1 — make adaptive codebooks physically evaluable

The full activation and weight codebooks are refitted deterministically from
the same 64-trace sequence field. Their nominal tensor representation is the
Round-21 representation; only the outer lossless stream changes from zlib to
standard-library LZMA. This cannot affect restored weights. It asks whether the
10 MB miss was a container-codec accident rather than a model-size barrier.

Three zlib component-pair artifacts then isolate which recurrent projection
families need the learned grid. The official Transformers
[Qwen3.5 implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modular_qwen3_5.py)
exposes separate `in_proj_qkv`, `in_proj_z`, and `out_proj` GDN matrices, with
24 of each in the 4B model. Each pair replaces exactly 48 W4 tensors and
retains the third family on its exact GPTQ grid.

| candidate | objective | adaptive families | outer codec | question |
|---|---|---|---|---|
| `aaac_act_full_lzma` | activation MSE | QKV + Z + out | LZMA-6 | primary full model |
| `aaac_weight_full_lzma` | weight MSE | QKV + Z + out | LZMA-6 | objective control |
| `aaac_act_qkv_z_zlib` | activation MSE | QKV + Z | zlib-6 | is output projection expendable? |
| `aaac_act_qkv_out_zlib` | activation MSE | QKV + out | zlib-6 | is the gate projection expendable? |
| `aaac_act_z_out_zlib` | activation MSE | Z + out | zlib-6 | is recurrent QKV the useful family? |

LZMA is charged by actual on-disk bytes and decoded by the same artifact
loader before ordinary BF16 restoration. A full model still outside the exact
ceiling is marked `SIZE-REJECTED`, not evaluated. The three partial artifacts
are not approximations to a guessed winner: their pairwise generation results
identify projection-family causality while preserving the familiar zlib path.

## Branch 2 — unbiased stochastic projection of learned updates

Nearest rounding maps every sub-half-step update to zero. Stochastic rounding
instead chooses the adjacent integer codes with probabilities that make the
expected code equal the continuous adapted target. It therefore preserves a
small learned direction in expectation without storing a residual, new scale,
or adapter. A hash of the declared seed and tensor name makes every physical
artifact exactly reproducible.

| candidate | correction gain | rounding seed | purpose |
|---|---:|---:|---|
| `sr_all_g05_s2201` | 0.5× | 2201 | conservative noise/update tradeoff |
| `sr_all_g10_s2201` | 1× | 2201 | exact learned-update expectation |
| `sr_all_g10_s2202` | 1× | 2202 | independent representation replicate |
| `sr_all_g20_s2201` | 2× | 2201 | stronger update / variance boundary |

Unlike Round 21, all three body families are expected to receive code changes.
The evidence records changed-code fractions and absolute integer steps by MLP,
GDN, and full attention. The two gain-1 seeds distinguish a robust distribution
effect from a lucky random code map. Stochastic rounding is not promoted from
unbiasedness; every artifact must pass generation.

## Physical and statistical contract

1. Every evaluated artifact is strictly below 1,682,400,000 on-disk bytes.
2. LZMA/zlib decompression must recover identical payload tensors; codec bytes,
   codebooks, scales, indices, predictor, and vocabulary ids are all charged.
3. Full AAAC replaces exactly 72 W4 GDN matrices; each partial arm replaces
   exactly 48 with a predeclared family pair.
4. Stochastic candidates preserve original scales, zero points and bit widths,
   contain no adapter, and are deterministic for a declared seed.
5. Funnel: n=30 ≥.70, n=100 ≥.80, then n=560.
6. Promotion requires n=560 accuracy above Round-18 `.896`. Evidence includes
   paired flips against both R18 and Round-21's exact no-change identity run.
7. Only a new frontier artifact survives cleanup; all restores, sensitivity
   caches, and reproducible losers are deleted after evidence collection.

## Interpretation matrix

- full activation LZMA fits and wins: adaptive grids become the new B body;
- full activation fits but loses: 41% local distortion reduction is not aligned
  with long-chain math behavior;
- activation beats weight: the calibration field matters beyond scalar fit;
- one partial pair beats full: a GDN family interaction, not more coverage;
- stochastic gain-1 seeds agree: sub-step preservation is a robust mechanism;
- gain-1 seeds diverge: stochastic variance is too large at this sample size;
- all stochastic rows lose: recovery must be trained on discrete codes rather
  than randomized after a continuous LoRA update.

## Progress and run

The suite has 42 resumable stages and a ten-minute heartbeat. Family builds are
atomic; completed evaluations are never repeated. Expected runtime is roughly
14–26 hours on two RTX 6000 Ada GPUs and longer on one GPU. LZMA compression is
CPU-bound, so additional GPUs accelerate evaluation but not that stage.

```bash
git pull
./scripts/setup_round22.sh
./scripts/run_round22.sh 2,3 data/traces.jsonl
python scripts/66_collect_round22.py
```

Three evaluation GPUs may be supplied. Artifact construction uses the first.
