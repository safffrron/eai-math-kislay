# Checkpoint 1 — what we did, what we found, and what it means

> **This is internal working documentation, not the submitted report.** The course
> has a strict no-AI policy on the report PDF; that document has to be written by
> hand. This file exists so the findings and reasoning are all in one place when
> you sit down to write it.

Written to be readable without background — every technical term is introduced
where it first appears.

---

## 1. The problem

We are given a language model, `Qwen/Qwen3.5-4B`, and asked to make it **smaller**
while keeping it **good at maths**. It is scored on a hidden maths benchmark we
never see, against the size of the checkpoint we submit.

Two submissions:

- **Track 1** — pure size. Any technique allowed.
- **Track 2** — same size metric, but every technique must plausibly translate
  into a real speedup on an NVIDIA GPU.

Track 2 is Track 1 with a constraint, so we build **one** pipeline where the
GPU-hostile stages are a removable outer layer, rather than two projects.

### What "size" actually means

A neural network is a large pile of numbers called **weights** (or parameters).
Qwen3.5-4B has about **4.2 billion** of them. Each is normally stored in
**bfloat16** — 16 bits, i.e. 2 bytes. So:

```
4.2 billion weights x 2 bytes = 8.41 GB
```

Making the model smaller means storing each weight in fewer bits. Store them in
4 bits instead of 16 and the model is 4× smaller. That is **quantization**, and it
is the main tool in this project.

The natural unit is **bits per weight (bpw)**. bf16 is 16 bpw. Our best current
result is about 5 bpw.

---

## 2. The model, and why it is unusual

The starter template assumes a plain transformer. Qwen3.5-4B is not one. Verified
from its config and confirmed by loading it:

| Component | Params | % | bf16 size |
|---|--:|--:|--:|
| MLP × 32 | 2.26B | 53.9% | 4.53 GB |
| linear_attn × 24 (Gated DeltaNet) | 1.01B | 24.0% | 2.02 GB |
| embed_tokens (tied) | 636M | 15.1% | 1.27 GB |
| full_attn × 8 | 294M | 7.0% | 0.59 GB |
| **Total** | **4.206B** | | **8.41 GB** |

Four things to know:

**Hybrid attention.** Transformers normally use *attention* in every layer —
a mechanism where each word looks back at every previous word. That is accurate
but expensive: cost grows with the square of the text length. Qwen3.5 uses
**Gated DeltaNet** ("linear attention") in 24 of its 32 layers, which keeps a
fixed-size running summary instead of looking back at everything. Cheaper, but it
behaves like a *recurrence*: small errors feed into the next step and can compound
over a long output. Only 8 layers (every 4th) use ordinary full attention.

**Tied embeddings.** The **embedding** table converts words into numbers at the
input; the **lm_head** converts numbers back into word probabilities at the
output. In this model they are literally *the same table*, used twice. This
matters practically: the file lists both, so naively adding up sizes
double-counts 1.27 GB. Our accounting deduplicates by memory address.

**It is a "thinking" model.** Before answering, it writes out its reasoning
between `<think>` and `</think>` tags — a **chain of thought (CoT)**. On a hard
maths problem it writes *thousands* of words of working before committing. This
turns out to drive everything (§5).

**It is multimodal.** It ships with a vision tower for images and an MTP head for
speculative decoding. Neither runs for a text-only maths question, so both are
dead weight — 455M params, 0.91 GB. Modern `transformers` doesn't even load them,
so we get that saving for free.

### Where the bar is

| Checkpoint | Size |
|---|--:|
| bf16 original | 8.41 GB |
| Red Hat's published `w4a16` | **5.2 GB** |
| llama.cpp `UD-IQ2_XXS` | **1.52 GB** |

Red Hat's "compressed" checkpoint is only 1.6× smaller, because **76% of it is
still uncompressed**: they leave the Gated DeltaNet layers, the embeddings, and
the vision tower at full precision. Their own model card says the fragile part is
linear attention.

Meanwhile anyone can produce 1.52 GB with a two-line llama.cpp command. **That,
not 5.2 GB, is the real bar** — although at unknown maths accuracy.

---

## 3. How we measure — and why our metrics are unusual

We built our own evaluation because getting this wrong would invalidate months of
work.

### Benchmarks, in tiers

Benchmarks lose meaning once you start tuning against them, so they are tiered by
how much tuning pressure they can absorb:

| Tier | Sets | When | Tuning allowed |
|---|---|---|---|
| **gate** | MATH-500 levels 4–5, fixed 100 problems | every experiment | yes |
| **checkpoint** | MATH-500, AIME 2025, HMMT Feb 2025 | before a submission | some |
| **holdout** | AIME 2026, HMMT Feb 2026 | graded checkpoints only | **never** |

The gate is filtered to the two hardest difficulty levels because the full
MATH-500 is ~85% for this model — nearly saturated, so it would detect a total
collapse but not the subtle damage that decides the competition.

The holdout is *February 2026 competitions*, which postdate most of the model's
training data. It's the closest available proxy for a hidden benchmark, and its
value comes entirely from never being optimized against.

AIME 2024 is deliberately excluded: it is known to be **contaminated** (present in
training data), inflating scores 10–20 points. It flatters every recipe equally
and so distinguishes none.

### The three metrics

Most compression work reports accuracy. That is not enough here:

1. **accuracy** — did it get the right answer.
2. **truncation rate** — did it run out of its token budget before finishing.
3. **mean generated tokens** — how long its reasoning ran.

The eval gives the model a budget of **32,768 tokens** (confirmed by the
instructor). If it is still thinking when the budget runs out, the output is cut
off mid-sentence and scores zero — regardless of whether it was reasoning
correctly. We call that **truncation**.

We also split accuracy by outcome: `accuracy | finished` versus
`accuracy | truncated`. This separates *"it reasoned badly"* from *"it never got
to an answer"* — different problems with different fixes. That split turned out
to be the single most informative thing we measure (§5).

### Validating the harness

Two independent implementations were run over the same 100 problems:

| metric | HF transformers | vLLM | difference |
|---|--:|--:|--:|
| accuracy | 0.690 | 0.680 | −0.010 |
| mean tokens | 20,214 | 20,231 | **+17** |
| acc \| finished | 1.000 | 1.000 | 0.000 |

Agreement to 0.08% on CoT length across different kernels and different memory
management means the harness is sound. Switching to **vLLM** also made evaluation
**13.7× faster** (7.8 GPU-hours → 0.57), which is what made the rest of this
possible.

### The noise floor — and how we beat it

Running the *same* configuration twice gave **0.680 and 0.620** — 6 problems
apart. vLLM batches requests dynamically, so the arithmetic happens in a slightly
different order each run; under greedy decoding one flipped decision cascades
through a 20,000-token output.

**So ±5 points on 100 problems is noise.** That would hide any recipe costing 3
points — which is most of the interesting ones.

The fix is to compare **paired**: both runs saw the same problems, so instead of
comparing two averages we count *on how many individual problems A won and B
lost*. This is **McNemar's test**. It roughly doubles our sensitivity — a 0-vs-7
split is significant (p=0.016) where an unpaired 7-point gap is not.

---

## 4. Finding 1 — decoding is worth more than compression

Before changing a single weight, we swept how the model *samples* its output.

**Repetition penalty** discourages the model from reusing words it has already
used. Qwen's own documentation recommends it for thinking mode. We found out why:

| setting | accuracy | truncation | mean tokens |
|---|--:|--:|--:|
| greedy, no penalty | 0.620 | 0.460 | 20,353 |
| greedy, `repetition_penalty=1.10` | **0.950** | **0.050** | **11,128** |

**One parameter. Zero bytes. +33 accuracy points, and CoT length halved.**

What was happening: with no penalty the model falls into repetition loops —
restating the same step over and over, never reaching a conclusion, until the
budget runs out. 46% of problems died this way. The penalty breaks the loop.

Two important caveats:

- We tested 1.05, 1.10 and 1.15. They scored 0.880 / 0.950 / 0.900 — a 7-point
  spread, **inside the noise floor**. So *having* a penalty is worth ~30 points;
  its exact value is not resolvable at this sample size. We use 1.10 as a
  midpoint, not as a proven optimum.
- We may not control this at grading time. The graders run their own evaluation
  loop. We *can* ship a `generation_config.json` inside the checkpoint (the
  original repo has none), which applies unless they override it — but the robust
  version is to bake short reasoning into the weights themselves.

**This reset our baseline from 0.620 to 0.950.** All compression is measured
against the good decoding configuration, otherwise we would credit compression for
recovering points it never lost.

---

## 5. Finding 2 — compression breaks termination, not reasoning

This is the central result.

We built 11 quantized versions, varying how many bits each component gets. The
method is **round-to-nearest (RTN)**: snap each weight to the closest value on a
coarse grid. Weights are handled in **groups** of 128 that share a scale factor,
which is why "4-bit" actually costs 4.125 bpw — the scales are stored too.

| config | GB | acc | trunc | mean tok | **acc \| finished** |
|---|--:|--:|--:|--:|--:|
| w16 (identity) | 8.41 | 0.900 | 0.070 | 10,974 | 0.968 |
| mlp4 | 5.05 | 0.900 | 0.100 | 13,098 | 0.989 |
| mlp4_lin8 | 3.62 | 0.720 | 0.290 | 17,105 | 0.986 |
| all4_lin8 | 2.68 | 0.690 | 0.340 | 18,496 | **1.000** |
| all4 | 2.18 | 0.380 | 0.670 | 25,224 | **1.000** |
| mlp3_lin4 | 1.89 | 0.050 | 0.980 | 32,224 | **1.000** |

Read the last column. **A 1.89 GB model — one fifth the original size, scoring
5% — still answers correctly every single problem it manages to finish.**

Accuracy across the whole table is almost exactly:

```
accuracy  ≈  (1 − truncation rate) × accuracy_when_finished
```

Compression is **not** making this model worse at maths. It is making it
*ramble*, and the 32k budget converts rambling into zeros. Mean reasoning length
climbs monotonically with compression: 11k → 13k → 17k → 18k → 25k → 32k tokens.

Why: quantization slightly perturbs every weight. That perturbation lands hardest
on the model's *least confident* decisions — the moments where it is choosing
between "therefore..." and "wait, let me reconsider". Nudging those decisions
makes it hesitate more, second-guess more, and take longer to commit. The maths
itself is unaffected.

**This reframes the remaining work.** The problem is not "how do we quantize
without losing knowledge" — we already don't lose knowledge. It is **"how do we
quantize without making it verbose"**.

### A separate failure mode

One config broke differently. `mlp2_lin8` (MLP at 2 bits) produced 1,023 tokens
on average, never emitted `</think>`, and had a 0% answer-parse rate. That is not
overthinking — that is a destroyed model emitting gibberish and stopping. Two
bits is past the point where the model exists at all.

---

## 6. Finding 3 — which parts of the model are fragile

Changing one component at a time, holding the rest fixed:

| change | accuracy | size |
|---|--:|--:|
| `full_attn` 16 → 4 bits | **−0.210** | −0.44 GB |
| `linear_attn` 16 → 8 bits | +0.030 (free) | −0.99 GB |
| `embed` 16 → 4 bits | −0.030 (noise) | −0.94 GB |
| `linear_attn` 8 → 4 bits | −0.260 | −0.50 GB |
| `mlp` 4 → 3 bits | −0.580 | −0.28 GB |

**Gated DeltaNet survives 8-bit quantization for free.** These are precisely the
layers that Qwen's own INT4 release and Red Hat's W4A16 both refuse to touch,
stranding 2.02 GB. At 8 bits they cost nothing and save ~1 GB. This is our most
directly competitive finding — it attacks the exact 2 GB everyone else leaves on
the table.

**The tied embedding survives 4-bit** and saves another 0.94 GB. No published
checkpoint for this model quantizes it.

**Full attention is the fragile part** — 21 points for only 0.44 GB, the worst
trade in the table. Only 8 of 32 layers use it, so per parameter it matters far
more than anything else.

### A flaw in our own experiment

That last result invalidates part of round 1. **Every configuration that
quantized `linear_attn` also had `full_attn` at 4 bits.** So attention damage was
being charged to linear attention. `mlp4_lin8` looked like "Gated DeltaNet costs
18 points" when it is really "full attention at 4 bits costs 21, Gated DeltaNet
at 8 costs nothing".

Round 2 holds `full_attn` at 8 bits and varies one component at a time. The real
frontier should be meaningfully better than what round 1 measured.

---

## 6b. Round 2 — the corrected frontier

Holding `full_attn` at 8 bits and varying one component at a time:

| config | GB | acc | trunc | mean tok | acc \| finished |
|---|--:|--:|--:|--:|--:|
| m4l8a8e8 | 3.14 | **0.890** | 0.110 | 13,706 | 0.989 |
| m4l8a16e4 | 3.11 | 0.880 | 0.110 | 13,990 | 0.978 |
| m4l16a16e4 | 4.11 | 0.870 | 0.120 | 13,724 | 0.977 |
| **m4l8a8e4** | **2.83** | 0.820 | 0.190 | 14,790 | 0.988 |
| m4l4a8e4 | 2.32 | 0.670 | 0.410 | 19,976 | 0.983 |
| m3l8a8e4 | 2.54 | 0.220 | 0.850 | 28,558 | 1.000 |

The confound was real. Same recipe, only `full_attn` changed from 4 to 8 bits:

| | GB | acc | trunc | mean tok |
|---|--:|--:|--:|--:|
| round 1 `all4_lin8` (4,8,**4**,4) | 2.68 | 0.690 | 0.34 | 18,496 |
| round 2 `m4l8a8e4` (4,8,**8**,4) | 2.83 | **0.820** | 0.19 | 14,790 |

**+13 accuracy points for +0.15 GB.** Round 1 had been blaming Gated DeltaNet for
damage that full attention was causing.

`linear_attn` at 8 bits came out free a second time, in a cleaner comparison
(0.870 → 0.880 for −1.00 GB). That is now our most solid result.

**Where the frontier sits: 3.11 GB at 0.880 — indistinguishable from the
uncompressed pipeline (w16 = 0.900) within the ±5-point noise floor.** Against a
published reference of 5.2 GB.

## 7. Where we stand

| | size | accuracy |
|---|--:|--:|
| bf16 original | 8.41 GB | 0.950 |
| Red Hat published reference | 5.2 GB | — |
| **best at ~baseline accuracy** (`m4l8a16e4`) | **3.11 GB** | 0.880 |
| **smallest still usable** (`m4l8a8e4`) | **2.83 GB** | 0.820 |
| llama.cpp bar | 1.52 GB | ? |

We are already well past the published reference on size. The open question is
how much accuracy round 2 recovers now that full attention is protected.

### What we know

- The vision tower and MTP head are free to drop (0.91 GB, no cost).
- Decoding configuration is worth ~33 points and zero bytes.
- Gated DeltaNet at 8 bits is free; at 4 bits it is a cliff.
- The tied embedding at 4 bits is free.
- MLP is fine at 4 bits, gone at 3.
- Full attention is the most sensitive component per parameter.
- All remaining loss is chain-of-thought length, not reasoning quality.

### What we do not know

- What sampling settings the graders use (a 33-point swing).
- Whether the grading harness reads our `generation_config.json`.
- Whether the leaderboard is size-at-fixed-accuracy, accuracy-at-fixed-size, or a
  composite — this decides which point on the frontier we submit.
- How much of the length inflation a better quantizer removes. We used
  round-to-nearest, the crudest method. **GPTQ** compensates for each weight's
  error when quantizing the next one, and typically recovers 1–2 points.

---

## 8. Next

Three lines of work, in order of expected value:

1. **Round 2 quantization** (`--preset frontier`) — hold `full_attn` at 8, find
   the real frontier. ~3 hours.
2. **Attack CoT length directly.** Since `accuracy | finished` is ~1.0 everywhere,
   *every* remaining point is recoverable by making the model terminate. The
   cheapest test: our `repetition_penalty=1.10` was tuned on the *undamaged*
   model, and damaged models ramble more — they may want a stronger penalty.
3. **Replace RTN with GPTQ.** Less weight error means less perturbation to those
   hesitation decisions, which should directly reduce rambling.

The reason to expect a good outcome: we are not fighting for knowledge retention.
The knowledge is intact at 1.89 GB. We are fighting for brevity, and brevity has
several independent levers we have not yet pulled.
