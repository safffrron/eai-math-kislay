# Checkpoint 2 — the frontier, and what the numbers taught us

> Internal working documentation, not the submitted report. The course forbids AI
> involvement in the report PDF; this exists so the findings are in one place when
> you write it by hand. [CHECKPOINT-1.md](CHECKPOINT-1.md) covers the setup,
> methodology and the first quantization ladder; this covers everything since.

---

## 1. Where we ended up

| Bucket | Band | Best entry | Size | Accuracy |
|---|---|---|--:|--:|
| **A** | ≤0.84 GB | — | — | **nothing viable** |
| **B** | 0.84–1.68 GB | `all3` | 1.65 GB | **0.000** |
| **C** | 1.68–3.36 GB | **`m5l6a8e4`** | **2.86 GB** | **0.950 — equals bf16** |

Reference points: bf16 is **0.940** (re-measured at rp=1.20 in checkpoint 3);
the identity-quantized pipeline check (`w16`) is **0.900**, which is exactly what
bf16 itself scores at rp=1.10 — the quantize/save/load path is lossless.

**Bucket C is finished.** 2.86 GB at 0.950 is 2.94× compression scoring *exactly*
what the uncompressed model scores — and doing it on fewer generated tokens
(10,838 vs bf16's 11,128). Against Red Hat's published W4A16 at **5.2 GB**, we
are 2.3 GB ahead at strictly better quality.

Accuracy here cannot rise: 0.950 is at or above the teacher's 0.940. `m5l6a8e8` spends another
0.32 GB and scores identically. The band still has 0.51 GB unspent, and that is
now correct rather than wasteful — there is nothing left to buy.

**Buckets A and B are empty**, and the cause is now precisely identified (§4).

---

## 2. The scoring change, and why it inverts the objective

Submissions are three per week, one per band, **scored on accuracy within the
band**. This is not a size/accuracy frontier — a 2.0 GB model and a 3.3 GB model
compete on equal terms in bucket C, and the 3.3 GB one simply has more bits to
spend.

**So there is no reward for coming in under your ceiling.** Every submission
should sit just below its limit — *unless accuracy has already saturated*, which
is what happened in bucket C. We spent the headroom and it bought nothing: 2.86
GB and 3.18 GB both score 0.950, which is the uncompressed model's 0.940 within
noise. Once you are at the teacher, unspent headroom stops being waste and
starts being margin against a stricter reading of "size" (§8, Q2).

This is encoded in `src/eaimath/buckets.py` so the ceilings can't drift, and
`scripts/results.py` prints the unspent headroom on every run.

---

## 3. Decoding is worth more than any compression choice we have made

Establishing this took two sweeps and it reframed everything after.

> **Revised in checkpoint 3.** The bf16 rows here were re-measured and the
> original reference retired. The corrected numbers are below; the paragraph
> about the optimum "rising with compression" was wrong and is struck.

| setting | accuracy | truncation | mean tokens |
|---|--:|--:|--:|
| greedy, no penalty | 0.620 | 0.460 | 20,353 |
| greedy + `repetition_penalty=1.10` | 0.900 | 0.070 | 10,974 |
| greedy + `repetition_penalty=1.20` | **0.940** | 0.060 | 10,491 |

**About +30 points for zero bytes.** The 46% truncation was a repetition
artifact, not problem difficulty — and this remains larger than any compression
decision we have made.

We originally reported +33 against a bf16 row of 0.950 at rp=1.10 that could not
be traced to any run. Two later measurements at that setting gave 0.820 and
0.900, so it has been replaced by `bf16_rp120`.

### ~~The optimal penalty rises with compression~~ — retracted

We claimed bf16 peaked at 1.10 and quantized models at 1.20, and read that as
damage requiring more anti-repetition pressure. Re-measuring bf16 shows it peaks
at **1.20** as well:

| model | at rp=1.10 | at rp=1.20 | best |
|---|--:|--:|--:|
| bf16 | 0.900 | **0.940** | 1.20 |
| `m4l8a8e4` (2.83 GB) | 0.820 | **0.900** | 1.20 |
| `m4l4a8e4` (2.32 GB) | 0.670 | **0.750** | 1.20 |

Nothing rises. The real finding is simpler and better supported: **rp ≈ 1.20 is
this model's optimum at every compression level we have measured**, 1.10 was
merely a bad default, and going past ~1.2 is expensive — `m3l6a8e8` drops from
0.300 to 0.030 at rp=1.35.

**Consequence, unchanged:** every measurement taken at rp=1.10 understates its
config, so all of rounds 1 and 2 is a lower bound.

---

## 4. The per-component sensitivity map — including where we were wrong

Round 1 produced a component ladder that rounds 2–4 substantially revised. Both
the result and the correction are worth reporting.

| component | round 1 verdict | final verdict |
|---|---|---|
| MLP | fine at 4, cliff at 3 | **5 bits is where it actually belongs** — 4→5 is +11 points |
| `linear_attn` (GDN) | **cliff between 8 and 4 bits** | **fine at 6, survives 5** |
| `full_attn` | −21 points at 4 bits | unchanged — the most fragile component |
| tied embedding | free at 4 bits | **conditionally free — depends on the MLP bits** |

### Components do not have independent costs

Round 4 concluded "embed@4 costs 8 points." Round 5 showed that is only true at
`mlp@4`:

| mlp | embed | size | accuracy |
|--:|--:|--:|--:|
| 4 | 8 | 2.89 GB | 0.920 |
| 4 | **4** | 2.57 GB | 0.840 |
| 5 | 8 | 3.18 GB | 0.950 |
| 5 | **4** | 2.86 GB | **0.950** |

The same 0.32 GB saving costs 8 points in one row and **zero** in the other. What
we had been calling per-component sensitivity is really a **shared error budget**:
at `mlp@4` the model is already near the edge, so any further damage tips it into
truncation; at `mlp@5` there is slack to absorb the embedding.

This is the same mistake as the round-1 confound, in a subtler form. There we
varied two components at once. Here we varied one component at a time but read
the result as a constant, when it was a slice through an interaction. **A
component ladder measured at one operating point does not transfer to another.**

### The confound we created and then caught

Every round-1 config that quantized `linear_attn` **also had `full_attn` at 4
bits**. Since `full_attn@4` costs 21 points on its own, that damage was being
charged to Gated DeltaNet. Holding `full_attn` at 8 and re-running:

| | GB | accuracy |
|---|--:|--:|
| round 1 `all4_lin8` (mlp4, **lin8, attn4**, emb4) | 2.68 | 0.690 |
| round 2 `m4l8a8e4` (mlp4, **lin8, attn8**, emb4) | 2.83 | **0.820** |

+13 points for +0.15 GB. The "GDN cliff" was mostly an attention artifact.

Round 4 then pushed GDN down and found **6 bits at 0.920 and 5 bits at 0.860** —
no cliff at all in the range we care about.

### Why this is our competitive edge

Every published Qwen3.5 quantization refuses to touch `linear_attn`. Qwen's own
INT4 config uses a single negative regex `"-:.*attn.*"` that strands both
attention types; Red Hat's ignore list contains `re:.*linear_attn.*`. That leaves
**2.02 GB uncompressed** and is why their W4A16 lands at 5.2 GB.

And the reason is **not accuracy**. It is two infrastructure facts:

- **[vLLM #35924](https://github.com/vllm-project/vllm/issues/35924)** — Marlin's
  `MIN_THREAD_N=64` cannot compile a GEMM for GDN's 48/32/16 output dims.
- **[vLLM #40252](https://github.com/vllm-project/vllm/issues/40252)** — an NVFP4
  build emitted `!!!!!!` for every prompt because the ignore list used stale
  tensor names and the GDN layers silently loaded as zeros.

The field leaves 2 GB on the table because of a kernel shape constraint and a
naming footgun. We quantize it and land 2.3 GB smaller at equal accuracy.

---

## 4b. The law has a floor, and bucket B is under it

Our most-cited finding is `accuracy ≈ (1 − truncation) × acc|finished`, with
`acc|finished` at 0.95–1.00 all the way down to 1.89 GB. Round 7 found where that
stops being true, and it stops hard.

Driving `all3` (1.65 GB) with progressively stronger anti-repetition:

| penalty | truncation | mean tokens | accuracy |
|--:|--:|--:|--:|
| 1.10 | 0.980 | 32,120 | 0.000 |
| 1.30 | 1.000 | 32,768 | 0.000 |
| 1.40 | 0.900 | 29,835 | 0.000 |
| **1.50** | **0.660** | **24,786** | **0.000** |

The decoding worked exactly as intended — truncation fell by a third, chains got
23% shorter. **Accuracy did not move off zero.** A third of problems now run to
completion and *none* of them are right, so `acc|finished` has gone from ~1.0 to
**0.000**.

That reverses the project's headline claim in this regime. Above ~2 GB,
compression breaks termination and the reasoning underneath is intact — which is
why decoding was worth ~30 points. Below it, the reasoning itself is gone, and
finishing sooner just produces a wrong answer sooner.

**Consequence: decoding is exhausted as a lever for bucket B**, and so is the
brevity-SFT plan that was premised on the same law. Nothing that makes the model
terminate can help a model that has nothing correct to terminate with.

---

## 5. What is actually blocking buckets A and B

Not the architecture. **The quantizer** — and round 7 closed every alternative.

We use round-to-nearest, chosen in Checkpoint 1 as a deliberate floor because it
needs no calibration data and is enough to *rank* components. That reasoning was
sound for ranking and wrong about the cost:

- RTN is the **worst measured method for CoT token inflation**: +42.5% at INT4,
  against GPTQ's +12.0% and rotation-based ParoQuant's +4.7%. At INT3 the spread
  across methods reaches **10×**. Since our accuracy is gated by truncation,
  token inflation is exactly what costs us points.
- The published recovery ladder at 3-bit on a 1.5B reasoner is
  **RTN 10.41 → GPTQ 52.42 → +KD 56.45 → +GRPO 58.51.**

**Our `all3` at 1.65 GB scoring 0.000 is the RTN row of that table.** It is not
evidence that 3.14 bits is impossible; it is evidence that RTN at 3.14 bits is.

Round 7 attacked that claim from every direction that did not require a new
quantizer:

| what we tried | result |
|---|---|
| **3-bit MLP with `lin@6 attn@8 embed@8`, rp=1.20** | **0.300** at 2.61 GB — vs 0.920 at mlp@4 |
| the same weights at rp=1.35 | 0.030 — over-penalised |
| 3-bit MLP **and** 3-bit GDN (`m3l3a8e8`) | 0.000 |
| group size 64 at 3 bits | 0.000 — finer groups do not help |
| repetition penalty up to 1.50 on `all3` | 0.000 at every setting |
| 2× and 4× MLP sharing, no recovery training | 0.000 |

### 3-bit MLP is damaged, not dead — and that is the good news

This is the number the whole bucket-B strategy turns on, so it is worth being
exact. Holding everything else healthy and dropping MLP from 4 bits to 3 takes us
from **0.920 to 0.300** — 62 points for 0.28 GB. Severe, but a long way from the
collapse we had been assuming from round 1's confounded rows.

It matters because of where it sits on the published recovery ladder. RTN 10.41
→ GPTQ 52.42 → +KD 56.45 → +GRPO 58.51 is a *fivefold* gain from changing the
quantizer at fixed bits. A component sitting at 0.300 under RTN is a plausible
candidate for that treatment. A component sitting at 0.000 would not have been.

**GDN, not MLP, is the thing to protect when bits get scarce.** `m3l6a8e8` scores
0.300; adding `lin@3` on top drops it to 0.000. That reverses the intuition we
carried out of rounds 1–4, where GDN looked like the cheap component to spend.

### The penalty optimum is a peak, not a ramp

We recorded "the optimal repetition penalty rises with compression" as a law, on
three configs that moved from 1.10 to 1.20. Round 7 shows it does not keep
rising: the same `m3l6a8e8` weights score **0.300 at rp=1.20 and 0.030 at
rp=1.35**. Over-penalising a damaged model costs 27 points.

So the rule is "retune per config", full stop — not "raise it as you compress".
The `all3` sweep is consistent: rp=1.30 made truncation *worse* than rp=1.10
(1.000 vs 0.980) before 1.40 and 1.50 improved it.

### Sharing needs recovery training, at any factor

Both 2× and 4× scored 0.000, so there is no gentle setting that survives naive
mean-merging. At 4× truncation was only 0.46 — the model finished half the
problems and got none right, the same signature as `all3` and quite unlike a
model that rambles. This sets the recovery-training bar for bucket A at
everything, exactly as the loop-aware-calibration literature predicts.

So bucket B still has one route, **a calibrated quantizer then QAT** — but it
now starts from a measured 0.300 rather than from zero.

So every "cliff" in `EXPERIMENTS.md` is provisional. Independent support: another
group shipped Qwen3.5-9B with SSM modules at IQ3_XXS — which our tree currently
calls impossible.

---

## 6. The arithmetic that sets the strategy

Body (non-embedding) = **3.570 B**. Tied embedding = **636 M, 15.1%**.

### The vocabulary is the biggest untouched lever

| vocab | params | @4.125 bpw |
|---|--:|--:|
| 248,320 (full) | 635.7 M | **327.8 MB** |
| 32,768 | 83.9 M | **43.3 MB** |

**285 MB — 34% of the entire bucket-A ceiling** — at near-zero risk: a 13k
vocabulary retains **98.6% coverage on MATH-500 and AIME**. Math is the easiest
domain to trim.

Round 4 made this *more* attractive, not less: since embedding precision is worth
~8 points, a small vocabulary at high precision beats a full vocabulary at 4 bits.

### Bucket B is a pure quantization problem

| body bpw | + 32k vocab | bucket |
|--:|--:|:--|
| 3.50 | **1605 MB** | **B** |
| 3.12 | **1438 MB** | **B** |

~3.0–3.5 bpw on the body, which is comfortably inside proven PTQ/QAT territory.
**No architecture change needed** — just a calibrated quantizer and a trimmed
vocabulary.

### Bucket A needs a second lever, and it should not be bits

Published QAT measurements show **3–4 bit saturates at 10 B tokens while
sub-2-bit needs 30 B** — sub-2-bit "breaks the grid" and must form new
representations. **Our budget is 1–3 B tokens.** Pushing bits down is the one
route our compute cannot afford.

4× MLP-only layer sharing takes the body from 3.57 B → 1.87 B:

| | size | bucket |
|---|--:|:--|
| @4.12 bpw + LoRA + 32k vocab | 1065 MB | B |
| **@3.12 bpw + LoRA + 32k vocab** | **831 MB** | **A** |

**Sharing, not pruning.** Depth pruning is disqualified for a long-CoT math
model: at 25% layer removal GSM8K goes 79.3% → 0.9%, and on AIME24 performance
collapses after a *single* layer. Looping deletes weights while keeping every
forward pass — measured at **+13.5 points over depth pruning at equal size**, and
a 1.4B looped model scores 82.40 on MATH-500 against 59.60 for a 4B dense one.

---

## 7. Engineering that had to be right

**Real bit-packing.** All sizes were analytic (quantize-then-dequantize, size
computed from the recipe). `pack.py` now produces genuine dense bytes and
verifies them: 3/4/8-bit pack to exactly **3.125 / 4.125 / 8.125 bpw**, 0.0%
error against the analytic prediction, with reconstruction matching the fake-quant
path to four decimals. Every number in `RESULTS.md` is a byte count we can ship.

**Merge-safe results storage.** Took three attempts. A single JSON array
conflicted on every pull; append-only JSONL still conflicted because both sides
append at the same end-of-file position (verified with `git merge-file`). The
working design is **one small file per checkpoint** under `experiments/records/`
— verified conflict-free with a real three-way merge. `RESULTS.md` is now a
gitignored build artifact.

**Measurement noise is the binding methodological constraint.** Two runs of the
*same* config gave 0.680 and 0.620 — vLLM's continuous batching is not bitwise
reproducible, and one flipped argmax cascades through a 20k-token generation.
**±5 points on n=100 is noise**, which is larger than most differences we have
been choosing between. The planned fix is to rank candidates by mean KL to the
bf16 teacher (≈1000× cheaper, no noise floor) and spend the expensive gate on the
top 3 only.

---

## 8. Open questions for the instructor

| # | Question | Stake |
|---|---|---|
| 1 | What sampling settings does the eval use? | ~30 points |
| 2 | Is size measured on disk or analytically? | **now the biggest live risk.** The vision tower + MTP head are 333 M params / **0.67 GB** that sit in the checkpoint folder but are never loaded by the text model and are excluded from our scored size. If graders weigh the folder, `m5l6a8e8` is 3.85 GB and **outside band C**. `m5l6a8e4` is 3.53 GB and also outside. Both are comfortably inside on the analytic number. Entropy coding is separately ~30% free on bf16 tensors if on-disk |
| 3 | Denominator 8.41 GB (text-only) or 9.31 GB (full repo)? | every ceiling moves ~11% |
| 4 | May a *different* base checkpoint be submitted? | a trimmed 4-bit Qwen3-1.7B-thinking is 733 MB and already scores AIME24 44.2 / MATH-500 92.1 — if disallowed, that is still the bar bucket A must clear |
| 5 | Is the 32k cap per-generation or pooled across the benchmark? | decides whether cross-problem budget reallocation exists |

---

## 9. What we would tell someone starting this project

1. **Measure termination, not just accuracy.** `accuracy ≈ (1 − truncation) ×
   accuracy_when_finished` explained every result we got. Accuracy alone would
   have sent us hunting for reasoning damage that was never there.
2. **Tune decoding before touching weights.** It was worth more than every
   compression decision combined, and it is free.
3. **Vary one thing at a time — then check the answer still holds elsewhere.**
   Round 1 confounded two components and we retracted it two rounds later. Round
   4 varied cleanly and we *still* had to retract, because the answer was a slice
   through an interaction rather than a constant. One clean measurement is a
   result at one operating point, not a law.
4. **Know your noise floor before trusting a delta.** We recorded ±0.010
   decisions against a ±5-point floor for two rounds.
5. **Never accept a low-bit model on perplexity or multiple-choice.** In a
   published 2-bit study, two of six methods scored fine on multiple-choice and
   emitted incoherent text. Generation with termination checks is the only
   trustworthy gate.
