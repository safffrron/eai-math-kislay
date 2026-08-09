# Plan

Working document. Every claim should be traceable to `RESULTS.md`,
`EXPERIMENTS.md`, or a cited paper. Updated as results land.

---

## 1. What we are optimizing

Three submissions per week, one per band, scored on **accuracy within the band**.
Three bands × two tracks = six submissions selected weekly.

| Bucket | Band | Size | bits/weight | Aim for |
|---|---|---|---|---|
| **A** | ≤10% | ≤840 MB | ≤1.60 | 820 MB |
| **B** | 10–20% | 840–1680 MB | 1.60–3.20 | 1650 MB |
| **C** | 20–40% | 1680–3360 MB | 3.20–6.40 | 3300 MB |

**No reward for coming in under the ceiling.** Every submission sits just below
its limit and spends the bits.

| | date | from 7 Aug |
|---|---|---|
| **Checkpoint 1** | 15 Sept 2026 | **39 days ≈ 5.6 weeks → ~15 submissions** |
| Checkpoint 2 | 15 Nov 2026 | 100 days |

CP1 is 30% of the course grade; its leaderboard component ~18%.

## 2. Where we stand

| Bucket | Ours | Best published | Verdict |
|---|---|---|---|
| **C** | **2.86 GB / 0.950** | Red Hat W4A16, 5.2 GB | **2.3 GB ahead, and at bf16 accuracy** |
| **B** | 1.65 GB / **0.000** | unsloth UD-IQ2_XXS, 1.52 GB, usable | we lose outright |
| **A** | nothing | nothing published | open field |

**Our entire deficit is below 3.2 bpw**, and it has one dominant cause: we use
round-to-nearest.

---

## 3. Five established results that constrain everything

**L1 — Compression breaks termination, not reasoning.**
`accuracy ≈ (1 − truncation) × acc|finished`, with `acc|finished` at 0.95–1.00
down to 1.89 GB. Red Hat's own table confirms it independently: the *same* 4-bit
weights lose **0.8 points on MATH-500 and 8.9 on AIME 2025** — damage scales with
required CoT length.

**L2 — Decoding is worth more than compression, and rp ≈ 1.20 is the optimum
everywhere.** Same weights: greedy 0.620, greedy + `repetition_penalty=1.20`
**0.940** — about +30 points for zero bytes.

*Restated in checkpoint 3.* This law previously read "the optimum *rises* with
compression (bf16 1.10, quantized 1.20)". Re-measuring bf16 shows it peaks at
1.20 as well (0.900 → 0.940), so nothing rises: **1.10 was simply a bad default**.
Going past ~1.2 is expensive — `m3l6a8e8` drops 0.300 → 0.030 at rp=1.35, and
`all3` truncates *worse* at 1.30 than at 1.10. Retune per config; do not
extrapolate upward with damage.

**L3 — RTN is the problem, and the fix is large.** RTN is the worst measured
quantizer for CoT token inflation (**+42.5% at INT4** vs GPTQ +12.0% vs
rotation-based +4.7%; 10× spread at INT3). The recovery ladder at W3G128 on a
1.5B reasoner is **RTN 10.41 → GPTQ 52.42 → +KD 56.45 → +GRPO 58.51**
(arXiv 2601.14888). **Our `all3` at 0.000 is the RTN row.** Every "cliff" in
`EXPERIMENTS.md` is an RTN measurement and is suspect — kaitchup shipped
Qwen3.5-9B with SSM modules at IQ3_XXS, which our tree currently calls impossible.

**L4 — Our measurement is too noisy for the decisions we make.** Gate is n=100
with a ±5-point floor, yet the tree records ±0.010 decisions. Mean KL to the bf16
teacher predicts downstream accuracy well (in a 25-model sweep, everything with
mean KLD < 0.05 scored like bf16) at ~1000× lower cost and no noise floor.

**L5 — Never accept a low-bit variant on likelihood or multiple-choice.** In an
11B 2-bit study, **two of six methods scored fine on multiple-choice and emitted
incoherent text**. A recursive-reasoner study found KD at 87% cell accuracy and
**0% puzzle-exact**. Our generation-based gate with termination metrics is already
the right instrument — keep it, and never substitute perplexity.

---

## 4. The arithmetic that sets strategy

Body (non-embedding) = **3.570 B**; tied embedding = **636 M (15.1%)**.

### Vocabulary trimming — the single biggest free win

| vocab | params | @4.125 bpw |
|---|--:|--:|
| 248,320 (full) | 635.7 M | **327.8 MB** |
| 65,536 | 167.8 M | 86.5 MB |
| **32,768** | **83.9 M** | **43.3 MB** |

**285 MB reclaimed = 34% of the entire bucket-A ceiling**, at near-zero risk:
a 13k vocabulary retains **98.6% coverage on MATH-500 and AIME**. Math is the
easiest domain to trim — far easier than code or multilingual.

### Pure quantization, no structural change

| body bpw | full vocab | 32k vocab | bucket |
|--:|--:|--:|:--|
| 4.12 | 2169 MB | 1884 MB | C |
| 3.50 | 1890 MB | **1605 MB** | **B** |
| 3.12 | 1722 MB | **1438 MB** | **B** |
| 2.00 | 1220 MB | 936 MB | B |
| 1.60 | 1042 MB | **757 MB** | **A** |

### What bucket B's budget actually forces

`python scripts/plan_configs.py --bucket B --min-attn 8` makes the constraint
visible, and it is sharper than "needs ~3 bpw":

| vocabulary | best recipe that fits | what it costs |
|---|---|---|
| 248,320 (full) | `m2l2a8e6` @ 1.66 GB | **MLP down to 2 bits** — our one total failure (gibberish, 0% parse) |
| **32,768** | **`m3l3a8e8` @ 1.67 GB** | full_attn *and* embed stay at 8 |

Without trimming, every recipe in the band spends either MLP or full_attn past
the point we have measured as breaking. With trimming, the only untested
ingredient left is 3-bit MLP. **Vocabulary trimming is therefore the enabling
move for bucket B, not merely a saving** — and that is why the first overnight
phase probes 3-bit MLP rather than anything in the band itself.

**Bucket B is a pure quantization problem.** It needs ~3.0–3.5 bpw on the body —
comfortably inside proven PTQ/QAT territory. No architecture change required.

### Bucket A needs a second lever — and this arithmetic was wrong the first time

This section previously put 4× MLP sharing + 3-bit + 32k vocab at **831 MB**,
inside bucket A, using a closed-form 29/32 shareable fraction. Computing it
against what `eaimath/sharing.py` actually ties gives **855 MB** — *outside* the
840 MB ceiling. The fraction missed two things: layers 0, 1 and 31 are protected,
and a factor that does not divide the remaining 29 leaves a trailing singleton
that shares with nobody and stays dense. At 4× that is **11 unique MLP blocks,
not 10.25**.

`scripts/plan_configs.py` now calls `sharing.sharing_groups` directly, so the
plan and the implementation cannot drift apart again.

| recipe | size | in A? |
|---|--:|:--|
| m3l3a3e3 + 4× share + 32k vocab | 855 MB | **no** |
| m3l3a8e8 + 8× share + 32k vocab | 980 MB | no |
| **m3l3a4e4 + 8× share + 32k vocab** | **791 MB** | **yes** |
| m3l3a3e3 + 4× share + 16k vocab | 838 MB | yes, barely |

Bucket A is still reachable at 3 bits rather than 1.6 — the token argument below
holds — but only with **8× sharing** (7 unique MLP blocks doing the work of 29),
or by pushing full_attn to 3–4 bits, the component measured at −21 points for
0.44 GB. There is no comfortable recipe here, which is exactly why the sharing
probe (W6 step 1) must run before anything else in this bucket.

### Why we buy compression structurally, not with bits

ParetoQ measures that **3-bit and 4-bit QAT saturate at 10 B tokens, while
sub-2-bit needs 30 B** — sub-2-bit "breaks the grid" and must form new
representations rather than nudge within one. **Our budget is 1–3 B tokens.**
Staying at 3–4 bits and paying for size with vocabulary + sharing is therefore
the only route that fits our compute.

### Why sharing, not pruning

**Depth pruning is disqualified for a long-CoT math model.** At 25% layer
removal, Llama-3.1-8B GSM8K goes **79.3% → 0.9%**, recovering only to 51.5% after
full finetuning. On AIME24, performance collapses after pruning a **single**
layer. Width pruning needs 50–380 B tokens in every published pipeline — 20–100×
our budget.

Looping deletes *weights* while keeping every *forward pass*. Measured:
recursive Gemma beats the depth-pruned baseline of equal size by **+13.5 points**.
And Ouro's 1.4B looped model scores **82.40 on MATH-500 vs 59.60 for a 4B dense**
model — recurrence improves knowledge *manipulation*, not storage, which is
exactly the axis a math-only target needs.

---

## 5. Workstreams, in execution order

### W1 — Trim the vocabulary *(~2 days, do first)*

285 MB for near-zero risk. Keep the trimmed vocabulary **closed under the
tokenizer's merge rules** and validate round-tripping on the full eval set
(LaTeX, Unicode operators, the CoT scaffolding). Doing it this way dissolves the
zero-logit trap entirely — there are no pruned rows left in the matrix, so
nothing can win an argmax with logit 0.

Keep the EOS and `</think>` rows at high precision regardless: termination is our
failure mode and those rows are the obvious mechanism.

### W2 — Replace RTN *(~3 days, the largest single accuracy move)*

EfficientQAT is the highest-ROI item in the whole plan: **2-bit Llama-2-70B on a
single A100-80GB in 41 h; 7B in 4.8 h → our 4B is ≈3 GPU-hours.** Block-wise
train-all-params, then train only quantization params end-to-end.

Fall back to GPTQ via `llm-compressor` (`actorder="weight"`, free +2 points) if
QAT stalls. Calibration: **75% general / 25% math** — pure task data wins on
trace alignment but loses via an ill-conditioned Hessian. Include **full
reasoning traces**, not problem statements alone: statements-only calibration is
documented to *induce* repetition loops, which is precisely our failure.

Then **re-run every cliff**. `mlp@3`, `GDN@4`, `mlp@2` are RTN artifacts until
proven otherwise.

### W3 — Fix the measurement loop *(~2 days, parallel with W2)*

Rank candidates by **mean KL to the bf16 teacher per byte** over ~500 math
prompts at ~2k tokens; spend the 32k-token gate on the top 3 only. This resolves
the decisions currently sitting inside noise (`g=64`, `linear_attn@8`, the
`m4l8a8e8`/`m4l8a16e4` tie). Paired McNemar on anything we claim.

### W4 — Zero-byte accuracy *(~2 days, applies to all buckets)*

- **Overthinking-marker logit penalty**: subtract λ from ~50 hesitation markers.
  Measured on a 3-bit model: MATH-500 **47.0 → 61.2%**, CoT 23.4k → 12.9k. Sweep
  λ × rp *jointly* — they suppress the same tokens.
- **Bake it into the weights.** Untie the LM head, store as
  `tied_embedding + sparse_delta` with delta non-zero only on marker rows:
  **50 × 2560 × 2 B = 256 KB, 0.03% of bucket A.** Survives greedy, sampled, any
  harness, any `generation_config.json` the grader ignores — converting our most
  fragile lever into our most robust one.
- **Budget-forced `</think>`** at ~26–28k tokens: turns a guaranteed zero into a
  guess. Pair with the penalty so we exit from a healthy state, not mid-loop.

### W5 — Bucket B *(target: beat unsloth's 1.52 GB)*

**B2 (default first attempt):** 32k vocab + **3.5-bit body** = 1605 MB.
**B1 (if 3.5 is comfortable):** 32k vocab + 3.0-bit body = 1438 MB, ~240 MB slack
to raise GDN a bit.

No architecture change. This is a pure W1 + W2 composition.

### W6 — Bucket A *(after B lands)*

**Step 1 — de-risk cheaply.** 2× MLP sharing at 4-bit with full vocab lands in
bucket B (~1590 MB). Run it there first: if sharing + LoRA recovery is going to
fail, it fails here at a forgiving bit-width instead of at 3-bit.

**Step 2 — A1:** 4× MLP sharing (layers 2–30, Middle-Cycle; never tie layer 0, 1
or 31) + rank-64 layer-wise LoRA + 3-bit body + 32k vocab = **831 MB**.
Initialize the shared block by permutation-aligned merging, not naive averaging.

**Mandatory when we tie anything: loop-aware calibration.** Naive PTQ on a
shared-weight model drops **>50%** — the same block sees different activation
statistics at each loop position, and error compounds multiplicatively along the
recurrence. Only ~5% of transform parameters need to be loop-specific, so the
storage cost is negligible; skipping it is not an option.

### W7 — Brevity training *(built, not yet run)*

`08_generate_traces.py` + `09_brevity_sft.py`, already corrected for concise
few-shot conditioning and difficulty-adaptive selection.

Sequencing correction: **train the quantized model too, not only bf16.** Brevity
in bf16 transfers as a general verbosity prior, but quantization-*induced*
inflation is not present in bf16 and cannot be trained out of it there. QAT is the
only intervention measured to Pareto-improve both tokens and accuracy.

Later, if slack: CRISP-style CoT self-distillation — **−56% length on MATH-500
with +3.3 points**, and a model generating half as many tokens has half as many
chances to derail.

### W8 — Track 2 / Track 2+ *(parallel, lower urgency)*

Track 2 core: **INT4 weight-only + INT8 + 2:4 sparsity**, defensible on both
sm_80 and sm_89. FP8 only in the *weight-only* framing on A100 (FP8-Marlin);
FP8 W8A8 is Ada-only.

Track 2+ kernel: **batch-1 W4A16 dequant-GEMV for Gated DeltaNet projection
shapes** — Marlin's `MIN_THREAD_N=64` cannot compile GDN's 48/32/16 output dims
(vLLM #35924), a documented hole exactly where our differentiator lives.

---

## 6. Architecture-specific warnings

1. **GDN is the least-charted 24% of the model.** Nobody has published W2 or W3
   on a selective-SSM/GDN layer. Plan mixed precision: GDN projections ≥1 bit
   above the MLPs.
2. **Keep the GDN recurrent state in FP32/BF16.** Casting the SSM state cache to
   FP16 under W8A8 caused **up to a 40% increase in verbosity** — which is
   exactly our failure mode.
3. **Group-aware constraint:** GDN head permutations must respect group
   boundaries or the broadcast pattern silently corrupts.
4. **Middle-Cycle only.** Never tie layers 0, 1, or 31 — independently found to
   be functionally distinct in Qwen3-4B.

## 7. Order of operations

1. **Trim vocabulary to ~32k.** 285 MB, a third of bucket A, near-zero risk.
2. **EfficientQAT at 3-bit and 2-bit.** ~3 GPU-hours; likely settles bucket B.
3. **Switch candidate ranking to KLD-per-byte**; gate the top 3 only.
4. **Marker penalty, baked into weights.**
5. **B2 → B1** for bucket B.
6. **2× MLP sharing at 4-bit in bucket B** as the sharing feasibility probe.
7. If it holds, **A1** for bucket A.
8. Brevity/CRISP late, as insurance against termination failure.

## 8. Open questions

| # | Question | Why it matters | Status |
|---|---|---|---|
| 1 | Grader's sampling settings? | ~30-point swing | **ask** — W4 makes it mostly moot |
| 2 | Size = bytes on disk or analytic? | If on-disk, entropy coding is ~30% free on bf16 tensors | **ask** |
| 3 | Denominator 8.41 GB or 9.31 GB? | Every ceiling moves ~11% | **ask** |
| 4 | May we submit a *different* base checkpoint? | Qwen3-1.7B-thinking trimmed + 4-bit = 733 MB, already AIME24 44.2 / MATH-500 92.1 | **ask** — if disallowed, it is still the accuracy bar bucket A must clear |
| 5 | Is the 32k cap per-generation or pooled? | Decides whether cross-problem budget reallocation exists | our data suggests per-generation |

## 9. Decision log

| Date | Decision | Why |
|---|---|---|
| Aug 6 | Truncation rate is a first-class metric | `acc\|finished` ≈ 1.0 everywhere; accuracy alone hides the mechanism |
| Aug 6 | vLLM eval backend | 13.7× faster, cross-validated to 0.08% on CoT length |
| Aug 6 | Gate = MATH-500 L4-5, n=100 | full MATH-500 saturated at ~0.845 |
| Aug 7 | `full_attn` stays ≥8 bits | @4 costs 21 points for 0.44 GB |
| Aug 7 | Reject group size 64 | no gain on three configs, +0.06 GB |
| Aug 7 | Retune `repetition_penalty` per config | optimum rises with compression |
| Aug 7 | Real bit-packing | verified 0.0% error vs analytic; submissions need real bytes |
| Aug 7 | **Move off RTN** | worst quantizer for token inflation; 42-point ladder starts here |
| Aug 7 | **Rank by KLD, gate top 3** | ±5-point floor cannot resolve our decisions |
| Aug 7 | **Vocabulary trim before anything else** | 285 MB = 34% of bucket A, 98.6% math coverage at 13k |
| Aug 7 | **Sharing, not pruning, for bucket A** | depth pruning collapses AIME after one layer; looping beats it by 13.5 pts at equal size |
| Aug 7 | **Stay at 3–4 bits, buy size structurally** | sub-2-bit QAT needs 30 B tokens; we have 1–3 B |
| Aug 7 | **Bucket C is closed at `m5l6a8e4`, 2.86 GB / 0.950** | equals bf16; more bits provably buy nothing. Only the n=560 tie-break remains |
| Aug 7 | **Component costs are not additive** | embed@4 costs 8 pts at mlp@4 and 0 at mlp@5 — re-measure any ladder at the operating point you will ship |
| Aug 7 | **Settle the on-disk size question before submitting** | 0.67 GB of vision+MTP sits unscored in the folder; on-disk measurement puts both C candidates out of band |
| Aug 7 | **Vocabulary trimming is bucket B's enabler, not a saving** | at full vocab every recipe in the band needs mlp@2 or attn@3, both measured as breaking |
| Aug 7 | **A1 respecified: 8× sharing, not 4×** | 4× + 3-bit + 32k is 855 MB, outside the band. The 831 MB figure was a closed-form error |
| Aug 7 | **Experiments live under `experiments/rounds/<round>/`** | a flat directory of 30+ runs carried no information about when or why |
| Aug 8 | **L1 holds only above ~2 GB** | rp=1.50 cut all3 truncation 0.98→0.66 for zero accuracy: below that, reasoning is gone, not termination |
| Aug 8 | **Decoding and brevity SFT are dead levers for bucket B** | both assume a model that reasons correctly and fails to stop. At 3-bit RTN it does not reason correctly |
| Aug 8 | **3-bit MLP is damaged, not dead: 0.300** | 62 pts below mlp@4, but a live starting point for a quantizer whose published gain is 5x |
| Aug 8 | **Protect GDN, not MLP, when bits get scarce** | m3l6a8e8 = 0.300, m3l3a8e8 = 0.000. Reverses the rounds 1–4 intuition |
| Aug 8 | **L2 corrected: the penalty optimum is a peak** | same weights, 0.300 at rp=1.20 and 0.030 at 1.35. "Retune per config", not "raise as you compress" |
| Aug 8 | **Sharing needs recovery training at any factor** | 2x and 4x both 0.000; there is no gentle setting that survives mean-merging |
| Aug 8 | **GPTQ/QAT is the only remaining route to bucket B** | not preferred among several — the alternatives are now measured and closed |
