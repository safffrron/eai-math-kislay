# CS6013 Efficient AI — Qwen3.5-4B, math domain

Compression recipe for `Qwen/Qwen3.5-4B` targeting a hidden math benchmark.
Two submissions: **Track 1** (pure memory) and **Track 2** (memory, restricted to
techniques with a real CUDA speedup story on Ampere).

## The model we are actually compressing

Qwen3.5-4B is *not* a plain dense transformer. Verified from its `config.json`
(reproduces the published 4.66B / 9.31 GB exactly):

| Component | Params | % | bf16 |
|---|---:|---:|---:|
| MLP × 32 (dense SwiGLU 2560↔9216) | 2.26B | 48.6% | 4.53 GB |
| linear_attn × 24 (Gated DeltaNet) | 1.01B | 21.7% | 2.02 GB |
| embed_tokens (248,320 × 2560, **tied**) | 636M | 13.6% | 1.27 GB |
| full_attn × 8 (head_dim 256, `attn_output_gate`) | 294M | 6.3% | 0.59 GB |
| vision tower (24 blocks) | 334M | 7.2% | 0.67 GB |
| MTP head (1 layer) | 121M | 2.6% | 0.24 GB |

32 layers, hybrid: 24 Gated DeltaNet (linear attention) + 8 full attention,
every 4th. Thinking model — emits `<think>…</think>` by default.

## Reference points

| Checkpoint | Size | MATH-500 | AIME25 |
|---|---:|---:|---:|
| BF16 baseline | 9.31 GB | 84.5 | 82.2 |
| RedHat `w8a8` INT8 | 6.1 GB | 83.9 | 81.2 |
| **RedHat `w4a16` — the reference to beat** | **5.2 GB** | 83.7 | **73.3** |
| llama.cpp `UD-IQ3_XXS` | 1.95 GB | — | — |
| **llama.cpp `UD-IQ2_XXS` — the real bar** | **1.52 GB** | — | — |

The published W4A16 reference is 5.2 GB, of which **76% is uncompressed weight**:
`linear_attn` (2.02 GB), embeddings (1.27 GB) and vision (0.67 GB) are all left
in BF16 because the standard recipes refuse to touch them. Recovering that 76%
is the project.

## Three things decide the score

1. **The tied embedding** — 1.27 GB that every reference leaves in BF16.
   Frequency-tiered (top ~24K math tokens at low bit + low-rank backfill) gets it
   to ~55 MB. Vocab trimming research shows 128K→13K still covers 98.6% of
   MATH-500/AIME tokens.
   **Trap:** never zero the pruned rows. Embeddings are tied, so a zero row gives
   logit exactly 0, which beats every negative logit — inside a long `<think>`
   block those rows win the argmax and generation dies. Always backfill.
2. **Gated DeltaNet** — the 1.01 GB everyone strands. INT8 is low-risk, INT4 is
   medium-risk and specifically threatens long CoT. The genuinely fragile part is
   tiny: `A_log`, `dt_bias`, `conv1d`, `in_proj_a/b` total ~0.02% of params, so
   keeping all of them in fp32 costs ~3 MB.
3. **Reasoning convergence, not accuracy.** Quantization damage on this model
   family shows up as *non-termination*, not wrong answers: W4A16 retains ~99% of
   MATH-500 while losing 11-20 points of AIME, and roughly doubles the truncation
   rate under a fixed token cap. GSM8K and perplexity are blind to this.

## Layout

```
src/eaimath/       library code
  model.py         load / inspect / strip vision+MTP / parameter budget
  data.py          benchmark registry (gate vs holdout tiers)
  generate.py      batched generation with termination bookkeeping
  evaluate.py      eval loop + the three metrics that matter
  answers.py       \boxed{} extraction (brace-matched) + math equivalence
scripts/           runnable entry points, numbered in execution order
experiments/       results — summary.json tracked, generations.jsonl ignored
reference/         the course starter template, unmodified, for submission format
```

## Setup

```bash
git clone https://github.com/safffrron/eai-math-kislay.git
cd eai-math-kislay
conda create -n eai python=3.11 -y
conda activate eai
pip install -e .
python scripts/00_env_check.py
```

`00_env_check.py` must pass before anything else — in particular it catches
`transformers < 5`, which cannot load the `qwen3_5` architecture at all.

## Running

```bash
# 1. Ground truth: module tree, real parameter budget, chat template.
#    Downloads ~9 GB. Commit the JSON it writes.
python scripts/01_inspect_model.py

# 2. Smoke test the eval loop end to end (~10 min).
python scripts/02_baseline_eval.py --datasets math500 --limit 5 --max-new-tokens 4096

# 3. The number everything else is measured against.
python scripts/02_baseline_eval.py --datasets math500 --limit 50 --max-new-tokens 32768
python scripts/02_baseline_eval.py --datasets aime25 --limit 30 --max-new-tokens 32768

# 4. The token-budget sweep — decides whether this is a bits problem or a tokens problem.
for cap in 4096 8192 16384 32768; do
  python scripts/02_baseline_eval.py --datasets aime25 --limit 30 --max-new-tokens $cap
done
```

Results land in `experiments/<run_name>/summary.json`.

## Reading the metrics

`truncation_rate` is the headline risk number, not accuracy. A recipe that holds
accuracy while inflating `mean_generated_tokens` is **not** safe — it will
collapse the moment the grader's cap is tighter than ours. `accuracy_when_finished`
vs `accuracy_when_truncated` separates "reasoned badly" from "never got there";
those need different fixes.

## Which GPU

| Stage | GPU | Why |
|---|---|---|
| inspect, baseline eval, quantization sweeps | **47 GB** | model is 9.3 GB bf16; hybrid attention keeps the KV cache small |
| QAT / distillation healing | **80 GB** | needs frozen bf16 teacher + student + optimizer states |

Default to the 47 GB box. Only phase 3 needs the 80 GB.

## Datasets

`math500` is the fast gate. `aime25` is the holdout — hard tail, where damage
shows. `aime24` is registered but marked contaminated (inflates scores 10-20
points over clean contests); diagnostic only, never for recipe selection.
