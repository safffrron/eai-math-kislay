# Round 22 — entropy-rescued codebooks and stochastic sub-grid correction

Status: **READY TO RUN**. Nine standalone Bucket-B candidates develop the only
two representation premises left open by Round 21.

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
