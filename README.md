# CS6013 Efficient AI — Qwen3.5-4B, math domain

Compression recipe for `Qwen/Qwen3.5-4B` targeting a hidden math benchmark.
Two submissions: **Track 1** (pure memory) and **Track 2** (memory, restricted to
techniques with a real CUDA speedup story on Ampere).

## The model we are actually compressing

Qwen3.5-4B is *not* a plain dense transformer. Verified from its `config.json`
(reproduces the published 4.66B / 9.31 GB exactly):

**Measured** on the real checkpoint (`scripts/01_inspect_model.py`):

| Component | Params | % | bf16 |
|---|---:|---:|---:|
| MLP × 32 (dense SwiGLU 2560↔9216) | 2.26B | 53.9% | 4.53 GB |
| linear_attn × 24 (Gated DeltaNet) | 1.01B | 24.0% | 2.02 GB |
| embed_tokens (248,320 × 2560, **tied** with `lm_head`) | 636M | 15.1% | 1.27 GB |
| full_attn × 8 (head_dim 256, `attn_output_gate`) | 294M | 7.0% | 0.59 GB |
| **Total (text-only)** | **4.206B** | | **8.41 GB** |

32 layers, hybrid: 24 Gated DeltaNet (linear attention) + 8 full attention,
every 4th. Thinking model — the chat template pre-fills `<think>`, so reasoning
is always on.

Two things worth knowing, both confirmed by inspection:

* **The vision tower and MTP head cost us nothing.** On transformers ≥ 5,
  `AutoModelForCausalLM` resolves to `Qwen3_5ForCausalLM` and never allocates
  them, so the 455M-param (0.91 GB) text-only saving is banked at load time.
* **`lm_head` is tied to `embed_tokens`.** They appear as two entries in the
  `state_dict` sharing one allocation, so a naive sum overstates the checkpoint
  by 636M params / 1.27 GB. `parameter_budget` deduplicates by storage pointer —
  this matters because checkpoint bytes is the metric we are graded on.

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

## Measured baseline — and what it means

`gate` (MATH-500 levels 4-5, n=100), BF16, greedy, 32,768-token cap
(**confirmed by the instructor as the eval budget**):

| metric | value |
|---|---:|
| accuracy | 0.690 |
| truncation rate | 0.430 |
| think-close rate | 0.570 |
| mean / median generated tokens | 20,214 / 19,569 |
| **accuracy \| finished** | **1.000** |
| accuracy \| truncated | 0.279 |

Decomposed: **57 finished → 57 correct. 43 truncated → 12 correct.**

**Cross-validated on two independent backends.** vLLM on the same 100 problems:
accuracy 0.680, truncation 0.450, mean tokens 20,231, `acc | finished` 1.000 —
mean CoT length agrees to 0.08%, and the 1-2 problem differences are expected
from kernel-level numeric divergence under greedy decoding. The harness is sound.

The uncompressed model makes **zero reasoning errors on anything it completes.**
Every point it loses, it loses by running out of budget. It spends a median of
19.5k tokens on a MATH level 4-5 problem, against a 32,768 cap.

**Superseded as the reference:** this was greedy decoding, and the sampling
sweep below shows most of that truncation is a decoding artifact. The real
baseline is **0.930 accuracy / 0.060 truncation** with `presence_penalty=1.5`.
The greedy numbers are kept because they are what first exposed the mechanism.

We are not only fighting "how few bits before it reasons worse" — we are also
fighting **"how few bits before it stops finishing."**
And the compression literature is unanimous that low-bit quantization *inflates*
CoT length 2-4x. Starting from 43% truncation, a 2x inflation is fatal on its own,
regardless of how good the weights are.

Two consequences:

1. **Truncation rate is the primary gate on every recipe**, ahead of accuracy.
2. **CoT shortening is a first-class lever, not a nice-to-have.** Anything that
   makes the model terminate sooner converts truncated problems into finished
   ones, and finished problems are ~100% correct here.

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

### vLLM cannot load a text-only Qwen3.5 checkpoint

vLLM registers only `Qwen3_5ForConditionalGeneration` and rejects a text-only
`Qwen3_5TextConfig` ([vllm#39231](https://github.com/vllm-project/vllm/issues/39231)):

```
TypeError: Invalid type of HuggingFace config.
Expected: Qwen3_5Config, found: Qwen3_5TextConfig
```

So quantized checkpoints are built with `load_model(..., multimodal=True)` — the
vision tower and MTP head ride along on disk purely so vLLM will load the file.
They are excluded from quantization *and* from the scored size, because a real
submission drops them (llama.cpp's text-only conversion of this model does exactly
that, landing at 8.42 GB against our computed 8.41 GB).

Watch the pattern ordering here: the vision tower's blocks contain `.mlp.`
submodules, so without an explicit exclusion they would be swallowed by the MLP
rule and pollute the accounting.

## The central finding: compression breaks termination, not reasoning

Across the whole 11-config ladder, **accuracy is almost exactly
`(1 - truncation_rate) x accuracy_when_finished`**, and
`accuracy_when_finished` stays at **0.95-1.00** all the way down to 1.89 GB:

| config | GB | acc | trunc | mean tok | **acc \| finished** |
|---|--:|--:|--:|--:|--:|
| w16 (identity) | 8.41 | 0.900 | 0.070 | 10,974 | 0.968 |
| mlp4 | 5.05 | 0.900 | 0.100 | 13,098 | 0.989 |
| mlp4_lin8 | 3.62 | 0.720 | 0.290 | 17,105 | 0.986 |
| all4_lin8 | 2.68 | 0.690 | 0.340 | 18,496 | **1.000** |
| all4 | 2.18 | 0.380 | 0.670 | 25,224 | **1.000** |
| mlp3_lin4 | 1.89 | 0.050 | 0.980 | 32,224 | **1.000** |

A 1.89 GB model still answers **every problem it finishes** correctly. Quantization
is not making this model reason worse — it is making it *ramble*, and the 32k cap
converts rambling into zeros. Mean CoT climbs monotonically with compression:
11k → 13k → 17k → 18k → 25k → 32k.

**So the remaining loss is a length problem, not a knowledge problem**, and the
highest-leverage work is whatever shortens CoT: better quantization (less
perturbation), per-config decoding tuning, or brevity SFT.

### Per-component sensitivity (one component changed, rest held)

| change | acc | size |
|---|--:|--:|
| `full_attn` 16 → 4 | **−0.210** | −0.44 GB |
| `linear_attn` 16 → 8 | +0.030 (free) | −0.99 GB |
| `embed` 16 → 4 | −0.030 (noise) | −0.94 GB |
| `linear_attn` 8 → 4 | −0.260 | −0.50 GB |
| `mlp` 4 → 3 | −0.580 | −0.28 GB |

Three results worth stating plainly:

* **`linear_attn` at INT8 is free.** These are the layers Qwen's own INT4 and
  RedHat's W4A16 both refuse to touch, stranding 2.02 GB. At 8 bits they cost
  nothing and save ~1 GB.
* **`embed` at INT4 is nearly free** and saves 0.94 GB. No published checkpoint
  quantizes the tied embedding.
* **`full_attn` at INT4 is the worst trade in the table** — 21 points for 0.44 GB.
  Only 8 of 32 layers use full attention, so per-parameter they are far more
  sensitive than anything else.

That last one means **round 1 confounded its own conclusion**: every config that
quantized `linear_attn` also had `full_attn` at 4 bits, so `full_attn` damage was
being charged to `linear_attn`. The `frontier` preset holds `full_attn` at 8.

Two distinct failure modes appeared. Everything above rambles into the cap. But
`mlp2_lin8` (MLP at 2 bits) does the opposite — 1,023 mean tokens, 0% parse rate,
never emits `</think>`. That is not overthinking, it is a destroyed model emitting
gibberish and stopping.

## Results

**[RESULTS.md](RESULTS.md)** is the ledger — one row per checkpoint, auto-generated
from `experiments/ledger.json`. Everything else in `experiments/` is working data.

## Layout

```
src/eaimath/       library code
  model.py         load / inspect / strip vision+MTP / parameter budget
  data.py          benchmark registry (gate vs holdout tiers)
  generate.py      batched generation with termination bookkeeping
  evaluate.py      eval loop + the three metrics that matter
  answers.py       \boxed{} extraction (brace-matched) + math equivalence
  quantize.py      group-wise fake-quant + exact analytic size accounting
  ledger.py        RESULTS.md generation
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
# Ground truth: module tree, real parameter budget, chat template.
python scripts/01_inspect_model.py
```

```bash
# Throughput check — decides batch size and whether toolchain fixes are worth it.
python scripts/bench_generate.py --batch-sizes 1 4 8 16
```

```bash
# Gate tier, data-parallel over 2 GPUs, then merge.
./scripts/run_sharded.sh 1,2 --datasets gate --batch-size 8 --max-new-tokens 32768
python scripts/03_merge_shards.py --prefix baseline_bf16_gate_t32768
```

Single-GPU runs still work with `--device cuda:0`. Results land in
`experiments/<run_name>/summary.json`; `generations.jsonl` is gitignored.

### Use the vLLM backend

The HF backend runs a fixed batch until *every* sequence stops. With 43%
truncation and a 32k cap, one long sequence pins the whole batch for 32,768 steps
while the other 15 sit finished and padded — which is why the first gate run took
**~4 hours per 50-problem shard**. vLLM retires finished sequences immediately
and admits new ones, and paged attention removes the cache-regrowth spike:

```bash
pip install -e '.[vllm]'
```

```bash
python scripts/02_baseline_eval.py --backend vllm --datasets gate --max-new-tokens 32768
```

Measured: **7.8 GPU-hours → 0.57 GPU-hours, a 13.7× speedup** on the gate run
(1071 output tok/s). vLLM also uses the proper fused Triton/FLA Gated DeltaNet
kernel, which is the fast path we could not get in the HF backend.

The HF backend remains the reference implementation and always works; keep it for
cross-checking any result that matters.

### Decoding is worth more than any compression technique will cost

The 2×2 sampling ablation (`scripts/04_sampling_sweep.py`, gate, n=100, 32k cap):

| config | acc | trunc | close | mean tok |
|---|---:|---:|---:|---:|
| greedy | 0.620 | 0.460 | 0.550 | 20,353 |
| **greedy + presence_penalty=1.5** | **0.930** | **0.060** | 0.940 | **10,713** |
| sampled (T=1.0, top_p .95, top_k 20) | 0.880 | 0.130 | 0.910 | 16,286 |
| sampled + presence_penalty=1.5 | 0.880 | 0.110 | 0.900 | 14,532 |

**One decoding parameter is worth +31 accuracy points, costs zero bytes, and
halves CoT length.** The 46% truncation was overwhelmingly a greedy repetition
artifact, not problem difficulty — `presence_penalty` collapses it to 6%.

Note the ablation separates the two effects: the penalty is what matters
(+0.310 under greedy), not the temperature. Greedy **with** the penalty beats
both sampled configs, so we keep determinism and fix repetition directly.

Consequences:

* **The reference baseline is 0.930, not 0.620.** Compression deltas are measured
  against the best decoding config, otherwise we would be "recovering" points
  that were never lost to compression.
* **We have CoT headroom again.** Mean 10.7k against a 32k cap means a 2×
  quantization-induced inflation still mostly fits. Compression is far less
  perilous than the greedy baseline implied.
* **`presence_penalty` is a vLLM/OpenAI concept — HF `generate` has no such
  argument.** The course harness uses HF, so the portable lever is
  `repetition_penalty`, and it works at least as well:

| config | acc | trunc | mean tok |
|---|---:|---:|---:|
| greedy, no penalty | 0.620 | 0.460 | 20,353 |
| greedy, `repetition_penalty=1.05` | 0.880 | 0.110 | 11,966 |
| greedy, **`repetition_penalty=1.10`** | **0.950** | **0.050** | 11,128 |
| greedy, `repetition_penalty=1.15` | 0.900 | 0.090 | 11,538 |
| greedy, `presence_penalty=1.5` (vLLM-only) | 0.930 | 0.060 | 10,713 |

  Read this carefully: the 1.05/1.10/1.15 spread is 7 points, inside the ±5 noise
  floor. **The penalty existing is worth +26 to +33 points; its exact value is not
  resolvable at n=100.** We use **1.10** as a reasonable midpoint and will confirm
  on the larger `checkpoint` tier before committing.

  This should ship in the restored checkpoint's `generation_config.json` — the
  base repo has none, so it applies unless the grader passes kwargs explicitly.
  The robust version is to bake brevity into the *weights* via SFT, which
  survives any decoding config.

### Measurement noise floor

Two vLLM runs of the *same* greedy config gave 0.680 and 0.620 — 6 problems
apart. vLLM's continuous batching is not bitwise reproducible: batch composition
varies, changing reduction order, and under greedy a single flipped argmax
cascades through a 20k-token generation.

**Treat ±5 points on n=100 as noise** for *unpaired* comparisons.

The fix is to compare **paired**, per example. Both runs saw the same problems, so
pairing cancels the shared difficulty variance and we test only what matters: on
how many problems did A win where B lost, versus the reverse. That is McNemar's
test, and `scripts/05_compare_runs.py` computes it exactly (binomial, not
chi-square, since discordant counts are small):

```bash
python scripts/05_compare_runs.py --a sampling_gate_greedy_t32768 \
                                  --b sampling_gate_greedy_rp110_t32768
```

It roughly doubles our sensitivity: 0-vs-7 discordant pairs is significant
(p=0.016) where an unpaired 7-point gap is not. It also reports the token-count
and termination deltas, which are often the real story when accuracy ties.

**Every compression comparison from here should use this**, not raw accuracy
differences. Note it needs `generations.jsonl`, which is gitignored — run it on
the machine that produced the runs.

## Reading the metrics

`truncation_rate` is the headline risk number, not accuracy. A recipe that holds
accuracy while inflating `mean_generated_tokens` is **not** safe — it will
collapse the moment the grader's cap is tighter than ours. `accuracy_when_finished`
vs `accuracy_when_truncated` separates "reasoned badly" from "never got there";
those need different fixes.

## Hardware

| Box | GPUs | Arch | Notes |
|---|---|---|---|
| `pandu` | 4 × RTX 6000 Ada, 50.9 GB | sm_89 (Ada) | shared lab box — **assume ≤ 2 free** |
| A100 box | 1 × A100, 80 GB | sm_80 (Ampere) | for QAT / distillation |

The model is 8.4 GB, so one GPU holds it comfortably. Default to `--num-shards 2`
on `pandu`; bump it only when GPUs are actually idle (`nvidia-smi`).

Never use `device_map="auto"` for eval — it pipeline-shards an 8.4 GB model
across GPUs and adds cross-device hops per layer for no benefit. Pin with
`--device cuda:N` and parallelize with `--num-shards` instead.

**Track 2 implication.** Ada (sm_89) has native FP8 (E4M3); Ampere (sm_80) does
not. Neither has Blackwell microscaling, so NVFP4/MXFP4 are out entirely. To stay
defensible on *both* our boxes, the Track 2 core should be **INT4 weight-only
(Marlin) + INT8 W8A8 + 2:4 structured sparsity**, with FP8 as a secondary
Ada-only argument rather than the main claim.

### Picking GPUs

`run_sharded.sh` takes **physical GPU ids** and sets `CUDA_VISIBLE_DEVICES` per
shard, so each shard sees its GPU as `cuda:0`:

```bash
./scripts/run_sharded.sh 2,3 --datasets gate --max-new-tokens 32768
```

Do **not** export `CUDA_VISIBLE_DEVICES` yourself first — the ids you pass would
then be reinterpreted relative to your filtered view, which produces
`invalid device ordinal`. The script refuses to run if it is already set.
`00_env_check.py` prints free memory per GPU so you can pick idle ones.

Ctrl-C stops the shards cleanly. (It didn't used to: POSIX gives commands started
with `&` in a non-interactive shell `SIGINT` set to *ignore*, so killing the
launcher left orphaned Python processes holding VRAM. The script now traps and
forwards the signal.) If you ever do find strays:

```bash
pkill -f 02_baseline_eval.py
```

Because the box is shared, `02_baseline_eval.py` **aborts** rather than starting a
run it predicts will OOM — pass `--force` to override.

### Batch size beats GPU count

Measured on one RTX 6000 Ada, 256 tokens, with `flash-linear-attention` installed:

| batch | tok/s total | tok/s per seq | peak GB |
|---:|---:|---:|---:|
| 1 | 48 | 48 | 8.5 |
| 8 | 376 | 47 | 9.0 |
| 16 | **756** | **47** | 9.5 |
| 32 | 964 | 30 | 10.5 |

Per-sequence throughput is flat to batch 16 and then falls off, so **batch 16 is
the sweet spot** — total throughput still rises at 32, but each sequence takes
~1.6× longer, which hurts when we care about wall clock per experiment. Raise
batch before adding GPUs; two GPUs then doubles it again (independent
processes), but only when cards are genuinely idle.

### The KV-cache "ladder" — why long-CoT runs OOM

`DynamicCache` grows by `torch.cat` on **every decode step**: allocate an
(n+1)-length tensor, copy, free the old one. Peak is therefore ~2× the
steady-state cache, and the allocator fragments. In `nvtop` this looks like a
staircase climbing until it hits the ceiling.

At batch 16 / 32k tokens that is 17.2 GB steady → **42.8 GB peak** against
41.9 GB free. It OOMs by a hair, which is exactly what we observed.

Two mitigations, both applied:

* `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is set at the top of the
  scripts, **before torch imports** (it has no effect once CUDA is initialized).
  This lets the allocator grow a segment in place instead of fragmenting.
* `estimate_memory` now budgets the regrowth transient rather than steady state,
  so the preflight predicts the real peak.

**Use `--batch-size 8`** (the default) for 32k-token runs: ~17 GB peak, safe on a
half-occupied card. Batch 16 should fit now with expandable segments (~29 GB
predicted) but has less margin; generation auto-halves on OOM either way.

VRAM cost is dominated by KV cache, which is unusually cheap here — only the 8
full-attention layers grow with length (32 KB/token); the 24 Gated DeltaNet
layers hold a fixed-size recurrent state. At 32k tokens that is ~1.07 GB per
sequence, so batch 16 ≈ 17 GB + 8.4 GB weights. `02_baseline_eval.py` prints an
estimate against free VRAM before starting, and generation auto-halves the batch
on OOM rather than losing the run.

## Deferred: `causal_conv1d` and the DeltaNet fast path

torch is `2.13+cu130` but the system toolkit is CUDA 12.8, and no prebuilt wheel
exists for that pair, so `causal-conv1d` fails a version-mismatch assert during
its source build.

Note pip aborts the *whole transaction* if any package in the command fails —
`pip install flash-linear-attention causal-conv1d` therefore leaves you with
**neither**. Install `flash-linear-attention` on its own.

transformers gates the Gated DeltaNet fast path on `fla` **and** `causal_conv1d`
together, so it still logs "fast path is not available" and still runs the torch
scan. Installing `fla` alone bought ~35% at batch 1 (36 → 48 tok/s) and ~10% at
batch 16.

**Decision: not worth chasing.** At batch 16 we get 756 tok/s, which puts a gate
run at ~18 min on one GPU. The remaining ~2-3× would save minutes, not hours.
Revisit only if eval wall clock becomes the bottleneck. If it does, the fix is to
match CUDA versions inside the env rather than fight the assert:

```bash
conda install -c nvidia cuda-nvcc=13.0 cuda-cudart-dev=13.0 && pip install ninja
```

```bash
CUDA_HOME=$CONDA_PREFIX pip install causal-conv1d --no-build-isolation
```

## Benchmark tiers

Tiered by how often we run them and how much tuning pressure their numbers can
absorb before they stop meaning anything. Pass a tier name directly:
`--datasets gate`.

| Tier | Sets | n | When | Tuning |
|---|---|---:|---|---|
| **gate** | `math500_hard` (MATH-500 levels 4-5, fixed 100-problem subsample) | 100 | every experiment | tune freely |
| **checkpoint** | `math500`, `aime25`, `hmmt_feb25` | 560 | before a weekly submission | some risk, accepted |
| **holdout** | `aime26`, `hmmt_feb26` | 63 | the two graded checkpoints only | **never tune** |

Rationale:

* **gate** is filtered to levels 4-5 because full MATH-500 is ~84.5 at bf16 and
  saturated — it detects collapse but not the subtle reasoning damage we care
  about. The subsample is a seeded shuffle, not a prefix (these sets are ordered
  by subject), and is identical across every run so recipes are comparable.
* **checkpoint** includes `hmmt_feb25` specifically because the model card
  reports 74.0 on it — a published bf16 number to validate our harness against.
  If we can't reproduce ~74, our harness is wrong before any compression.
* **holdout** is Feb 2026 contests, post-dating most training data. This is the
  closest proxy to an eval that "is not available in public domain today". Its
  value is entirely in never having been optimized against.
* `aime24` is registered as **diagnostic** only — measurably contaminated
  (inflates 10-20 points over clean contests), so it flatters every recipe
  equally and discriminates between none.
