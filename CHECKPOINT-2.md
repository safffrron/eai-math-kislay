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
| **C** | 1.68–3.36 GB | **`m4l6a8e8`** | **2.89 GB** | **0.920** |

Reference points: bf16 is **0.950**; the identity-quantized pipeline check
(`w16`) is **0.900**, and our ±5-point noise floor makes those indistinguishable
from each other and from 0.920.

**Bucket C is effectively solved.** 2.89 GB at 0.920 is 2.9× compression with no
measurable accuracy loss, against Red Hat's published W4A16 at **5.2 GB** — we
are 2.3 GB ahead of the best published safetensors checkpoint at equal quality.

**Buckets A and B are empty**, and the cause is now precisely identified (§4).

---

## 2. The scoring change, and why it inverts the objective

Submissions are three per week, one per band, **scored on accuracy within the
band**. This is not a size/accuracy frontier — a 2.0 GB model and a 3.3 GB model
compete on equal terms in bucket C, and the 3.3 GB one simply has more bits to
spend.

**So there is no reward for coming in under your ceiling.** Every submission
should sit just below its limit. Our current best in bucket C leaves **0.47 GB
unspent**, which is pure waste — the `bucketC` preset exists to reclaim it.

This is encoded in `src/eaimath/buckets.py` so the ceilings can't drift, and
`scripts/results.py` prints the unspent headroom on every run.

---

## 3. Decoding is worth more than any compression choice we have made

Establishing this took two sweeps and it reframed everything after.

| setting | accuracy | truncation | mean tokens |
|---|--:|--:|--:|
| greedy, no penalty | 0.620 | 0.460 | 20,353 |
| greedy + `repetition_penalty=1.10` | **0.950** | 0.050 | 11,128 |

**+33 points for zero bytes.** The 46% truncation was a repetition artifact, not
problem difficulty.

Then a second, subtler result: **the optimal penalty rises with compression.**

| model | best rp | accuracy at rp=1.10 | at rp=1.20 |
|---|--:|--:|--:|
| bf16 | 1.10 | 0.950 | 0.900 |
| `m4l8a8e4` (2.83 GB) | **1.20** | 0.820 | **0.900** |
| `m4l4a8e4` (2.32 GB) | **1.20** | 0.670 | **0.750** |

+8 points on each, reproduced three times. The mechanism is documented: quantization
error concentrates on high-entropy branch tokens (correlation ρ = 0.92 between
position-level KL and next-token entropy), so a damaged model hesitates more and
needs more anti-repetition pressure.

**Consequence:** every measurement we took at a fixed penalty *understates* its
config. All of round 1 and 2 is a lower bound.

**We have not seen this reported anywhere**, and it is a clean, cheap result for
the write-up.

---

## 4. The per-component sensitivity map — including where we were wrong

Round 1 produced a component ladder that rounds 2–4 substantially revised. Both
the result and the correction are worth reporting.

| component | round 1 verdict | final verdict |
|---|---|---|
| MLP | fine at 4, cliff at 3 | unchanged — but the cliff is RTN-specific (§5) |
| `linear_attn` (GDN) | **cliff between 8 and 4 bits** | **fine at 6, survives 5** |
| `full_attn` | −21 points at 4 bits | unchanged — the most fragile component |
| tied embedding | free at 4 bits | **not free: embed 4→8 buys ~8 points** |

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

## 5. What is actually blocking buckets A and B

Not the architecture. **The quantizer.**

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
| 1 | What sampling settings does the eval use? | 33 points |
| 2 | Is size measured on disk or analytically? | entropy coding is ~30% free on bf16 tensors if on-disk |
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
3. **Vary one thing at a time.** Our round-1 ladder confounded two components and
   produced a conclusion we had to retract two rounds later.
4. **Know your noise floor before trusting a delta.** We recorded ±0.010
   decisions against a ±5-point floor for two rounds.
5. **Never accept a low-bit model on perplexity or multiple-choice.** In a
   published 2-bit study, two of six methods scored fine on multiple-choice and
   emitted incoherent text. Generation with termination checks is the only
   trustworthy gate.
