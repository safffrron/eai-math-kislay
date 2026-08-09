# Handoff — state of the project at checkpoint 3

A factual briefing for someone picking this up cold. It records what the task is,
what has been measured, and what has not been tried. It deliberately does not
recommend a next step.

---

## 1. The task

Semester project for CS6013 Efficient AI (60% of the course grade). Compress
`Qwen/Qwen3.5-4B` for a **hidden math benchmark** that is not in the public
domain and postdates the model.

**Scoring.** Three submissions per week, one per compression band. The
leaderboard ranks **accuracy within each band**, not on a size/accuracy frontier
— so a model at the bottom of a band competes on equal terms with one at the
top, and there is no reward for coming in under a ceiling. Two tracks: Track 1 is
pure size; Track 2 restricts to techniques with a real CUDA speedup story. Three
bands × two tracks = six submissions selected weekly.

| Band | Fraction of original | Size ceiling |
|---|---|--:|
| A | ≤10% | 0.84 GB |
| B | 10–20% | 1.68 GB |
| C | 20–40% | 3.36 GB |

Denominator used here is 8.41 GB (text-only parameters). Whether the graders use
that or the 9.31 GB full repository is unresolved (§7).

**Rules confirmed with the instructor.** Retraining is allowed — the submission
is a model plus compression and decompression code, and "we can do whatever we
like". Maximum generation length is 32,768 tokens.

**Deadline.** Checkpoint 1 is 15 September 2026; checkpoint 2 is 15 November 2026.

**Hardware.** A shared lab box `pandu` with 4 × RTX 6000 Ada (48 GB, sm_89) —
assume at most two are free — and a separate A100 80 GB (sm_80). Work is written
locally, pushed to GitHub, pulled and run on the server.

---

## 2. The model

Qwen3.5-4B is a **hybrid** architecture, which matters for almost everything
below:

- 32 decoder layers: **24 Gated DeltaNet** (linear attention) layers and **8 full
  attention** layers, every 4th.
- hidden size 2560, MLP intermediate 9216.
- full attention: head_dim 256, 16 query heads, 4 KV heads, `attn_output_gate`.
- vocabulary 248,320, embeddings **tied** to `lm_head`.
- a thinking model — the chat template pre-fills `<think>`.
- ships with a vision tower and a multi-token-prediction head that a text-only
  math eval never executes.

Parameter budget, verified against the checkpoint (tied weights deduplicated by
storage pointer — summing the state dict naively overstates by 636 M params /
1.27 GB):

| component | params | share |
|---|--:|--:|
| MLP | 2,264,924,160 | 53.9% |
| linear attention (GDN) | 1,006,632,960 | 24.0% |
| tied embedding | 635,699,200 | 15.1% |
| full attention | 293,601,280 | 7.0% |
| **total (text-only)** | **4,205,751,296** | **8.41 GB bf16** |

Body excluding the embedding is 3.570 B. The vision tower and MTP head are a
further 333,514,240 params / **0.67 GB that sit in the checkpoint folder but are
never loaded**; they are excluded from the scored size here, which is one of the
open questions.

---

## 3. Method and tooling

**Quantization.** Simulated ("fake") quantization: weights are quantized then
dequantized back to bf16, so a saved checkpoint is an ordinary HF model that vLLM
loads unchanged. The *scored* size is computed analytically from the recipe.
`pack.py` performs real dense bit-packing and verifies the analytic sizes to
0.0% error, so quoted sizes are byte counts that exist.

Everything measured so far uses **round-to-nearest (RTN)**, group size 128,
symmetric, chosen as a deliberate floor because it needs no calibration data.
The SSM recurrence parameters (`A_log`, `dt_bias`, `conv1d`, `in_proj_a/b`,
norms, biases — about 0.02% of weights) are held at bf16 throughout.

Recipes are named `m<mlp>l<linear_attn>a<full_attn>e<embed>`, e.g. `m5l6a8e4` is
MLP at 5 bits, GDN at 6, full attention at 8, embedding at 4. Suffixes record
variants: `_rp12` for repetition_penalty 1.20, `_g64` for group size 64, `_sh4`
for 4× MLP sharing, `_v32k` for a restricted vocabulary.

**Evaluation.** vLLM, greedy, 32,768-token cap. Three tiers:

| tier | contents | n |
|---|---|--:|
| `gate` | MATH-500 levels 4–5 | 100 |
| `checkpoint` | MATH-500 full + AIME 2025 + HMMT Feb 2025 | 560 |
| `holdout` | AIME 2026 + HMMT Feb 2026 — never tuned against | 63 |

Four metrics are recorded, not just accuracy: **accuracy**, **truncation rate**
(hit the token cap), **`acc | finished`** (accuracy over only the problems that
terminated), and mean generated tokens. Separating truncation from correctness
turned out to drive most of the analysis.

**Noise floor is ±5 points at n=100.** vLLM's continuous batching is not bitwise
reproducible and one flipped argmax cascades through a 20k-token generation. Two
runs of the same configuration have differed by 6 problems.

**Repository conventions.** Results live as one JSON file per checkpoint under
`experiments/records/` (chosen after a single JSON array and an append-only JSONL
both conflicted between machines). Runs are filed under
`experiments/rounds/<round>/`, each with a `ROUND.md`. `RESULTS.md` and
`EXPERIMENTS.md` are generated and gitignored — rebuild with
`python scripts/results.py` and `python scripts/render_tree.py`.
`python scripts/status.py` cross-checks every run against the ledger.
`python scripts/plan_configs.py --bucket B` enumerates which recipes fit a band.

---

## 4. Measured results

Reference points, all on `gate` unless noted:

| | size | accuracy | truncation | mean tokens |
|---|--:|--:|--:|--:|
| bf16, greedy, no penalty | 8.41 GB | 0.620 | 0.460 | 20,353 |
| bf16, greedy, rp=1.10 | 8.41 GB | 0.900 | 0.070 | 10,974 |
| **bf16, greedy, rp=1.20** | 8.41 GB | **0.940** | 0.060 | 10,491 |
| `w16` identity quantization | 8.41 GB | 0.900 | 0.070 | 10,974 |

The identity-quantization check is numerically identical to bf16 at the same
decoding setting, so the quantize → save → reload path is lossless.

Selected quantization results (all at rp=1.20 unless the name says otherwise):

| recipe | size | accuracy | truncation | note |
|---|--:|--:|--:|---|
| `mlp4` | 5.05 GB | 0.900 | 0.100 | MLP only; GDN untouched |
| `m5l6a8e8` | 3.18 GB | 0.950 | 0.040 | |
| `m4l8a8e8` | 3.14 GB | 0.920 | 0.070 | |
| **`m5l6a8e4`** | **2.86 GB** | **0.950** | 0.040 | current bucket C entry |
| `m4l8a8e4` | 2.83 GB | 0.900 | 0.100 | |
| `m3l6a8e8` | 2.61 GB | 0.300 | 0.700 | MLP at 3, everything else healthy |
| `m3l6a8e8` @ rp=1.35 | 2.61 GB | 0.030 | 0.950 | same weights, higher penalty |
| `m4l4a8e4` | 2.32 GB | 0.750 | 0.270 | |
| `m3l3a8e8` | 2.23 GB | 0.000 | 0.990 | MLP and GDN both at 3 |
| `mlp2_lin8` | 2.11 GB | 0.000 | 0.000 | gibberish, stops at 1k tokens |
| `m4l6a8e4` + 2× MLP sharing | 2.06 GB | 0.000 | 0.880 | no recovery training |
| `m4l6a8e4` + 4× MLP sharing | 1.81 GB | 0.000 | 0.460 | no recovery training |
| `all3` (everything at 3 bits) | 1.65 GB | 0.000 | 0.980 | |
| `all3` @ rp=1.50 | 1.65 GB | 0.000 | 0.660 | |

Bucket C validated on the 560-problem `checkpoint` tier:

| recipe | size | overall | aime25 | hmmt_feb25 | math500 |
|---|--:|--:|--:|--:|--:|
| `m5l6a8e4` | 2.86 GB | 0.905 | **0.633** | **0.500** | 0.946 |
| `m5l6a8e8` | 3.18 GB | **0.912** | 0.533 | 0.433 | **0.964** |

The per-set split reverses the aggregate: the larger model wins overall by 0.7
points and loses the two contest sets by 5 problems out of 60, because MATH-500
is 89% of that tier. Five problems out of sixty is inside noise at that sample
size.

On AIME 2025, `m5l6a8e4` answered **19 of 19 finished problems correctly** —
`acc | finished` = 1.000, and all 11 losses are truncations.

**Current state by band:** C is filled at 2.86 GB; A and B are empty.

---

## 5. What has been established

1. **`accuracy ≈ (1 − truncation) × acc|finished`, above roughly 2 GB.** In that
   range `acc|finished` sits at 0.94–1.00, so compression damages termination
   rather than reasoning: the model rambles past the cap rather than reasoning
   worse.

2. **Below ~2 GB that reverses.** Driving `all3` with `repetition_penalty` 1.30 /
   1.40 / 1.50 moved truncation 0.98 → 0.90 → 0.66 and chains 23% shorter, and
   accuracy stayed at exactly 0.000 at every setting. A third of problems finish
   and none are correct.

3. **Decoding is worth about +30 points for zero bytes** (greedy 0.620 → 0.940 at
   rp=1.20), which is larger than any compression decision made so far. The
   optimum is rp ≈ 1.20 and it does **not** move with compression — bf16 peaks
   there too. Going past it is expensive: `m3l6a8e8` drops 0.300 → 0.030 at
   rp=1.35, and `all3` truncates *worse* at 1.30 than at 1.10.

4. **Per-component sensitivity, measured with the others held healthy:**
   full attention is the most fragile (−21 points at 4 bits for 0.44 GB); GDN
   runs at 6 bits free and survives 5; MLP is the highest-value component
   (4 → 5 bits is +11 points for 0.29 GB, and no precision elsewhere compensates
   for MLP at 4); embedding precision **interacts** with MLP precision — dropping
   embed 8 → 4 costs 8 points at MLP@4 and nothing at MLP@5.

5. **Component costs are not additive.** The point above is the general lesson: a
   ladder measured at one operating point does not transfer to another.

6. **Group size 64 helps nowhere**, tested at 4–6 bits and again at 3.

7. **Naive MLP layer sharing scores 0.000 at both 2× and 4×** with no recovery
   training. At 4× truncation was only 0.46 — the model finished half the
   problems and got none right, a different signature from rambling.

8. **Every published Qwen3.5 quantization leaves GDN in bf16** — Qwen's own INT4
   config skips `-:.*attn.*`, Red Hat's ignore list contains `re:.*linear_attn.*`
   — stranding about 2 GB, which is why their W4A16 lands at 5.2 GB. The
   documented reasons are infrastructural rather than accuracy-based: vLLM
   #35924 (Marlin's `MIN_THREAD_N=64` cannot compile a GEMM for GDN's 48/32/16
   output dims) and vLLM #40252 (an NVFP4 build silently loaded GDN as zeros
   because the ignore list used stale tensor names).

### Conclusions that were reached and then withdrawn

Recorded because the pattern matters more than the individual errors — three of
the seven rounds corrected an earlier one.

- "GDN has a cliff between 8 and 4 bits" — the damage belonged to `full_attn@4`,
  which was varied at the same time.
- "embed@4 is free" (held twice), then "embed@4 costs 8 points" — it is
  conditional on the MLP bit-width.
- "The optimal penalty rises with compression" — bf16 peaks at 1.20 as well; 1.10
  was simply a poor default.
- "4× sharing + 3-bit + 32k vocabulary fits bucket A at 831 MB" — computed
  against the actual tying it is 855 MB, outside the band.
- A bf16 reference of 0.950 that matched no run on any machine; two later
  measurements at that setting gave 0.820 and 0.900.

---

## 6. Measurement failures worth knowing about

Each produced a plausible-looking number and none announced itself.

- A vocabulary-restriction probe read the wrong JSON field, so its keep-set came
  from problem statements rather than reasoning traces. It restricted the model
  to about 4k tokens and scored 0.010 at 99% truncation, which says nothing about
  vocabulary trimming. **That question is therefore unanswered, not answered
  badly.**
- Ledger records were keyed by recipe without the evaluation suite, so a
  560-problem run silently overwrote the 100-problem record of the same recipe.
- A group-size-64 sweep predating variant naming wrote into the group-size-128
  runs' directories, so four directories held results belonging to a different
  recipe while the ledger held the right ones.
- A hardcoded `gate`-tier bf16 row was printed beneath `checkpoint`-tier tables,
  inviting a comparison between numbers measured on different problem sets.

What caught these were cross-checks that did not depend on the thing being
checked: counting records against expected runs, recomputing sizes from the code
that implements them, and re-deriving results from run directories.

---

## 7. Unresolved questions for the instructor

| # | Question | Why it matters |
|---|---|---|
| 1 | What sampling settings does the grader use? | Decoding is a ~30-point swing, and `repetition_penalty` may be overridden |
| 2 | Is size measured as bytes on disk, or analytically from the recipe? | The unused vision tower and MTP head are 0.67 GB in the folder — on-disk measurement moves the current bucket C entry from 2.86 GB to 3.53 GB, outside the band |
| 3 | Is the denominator 8.41 GB (text-only) or 9.31 GB (full repo)? | Every ceiling moves about 11% |
| 4 | May a different base checkpoint be submitted? | A trimmed 4-bit Qwen3-1.7B-thinking is 733 MB and already scores AIME24 44.2 / MATH-500 92.1 |
| 5 | Is the 32,768-token cap per generation or pooled across the benchmark? | Decides whether budget can be reallocated between problems |

---

## 8. What has not been attempted

Listed without ordering or preference.

- Any calibrated quantizer — GPTQ, AWQ, EfficientQAT, ParoQuant, QuIP/QTIP
  trellis codebooks. Everything measured so far is RTN, which published
  comparisons put at the bottom of the range: on a 1.5B reasoner at 3 bits the
  reported ladder is RTN 10.41 → GPTQ 52.42 → +distillation 56.45 → +RL 58.51,
  and RTN is the worst measured method for chain-of-thought token inflation
  (+42.5% at INT4 against GPTQ's +12.0%).
- Quantization-aware training or any post-compression recovery training.
- Vocabulary trimming (the probe that was meant to size this was invalid).
- Layer sharing with recovery training, loop-aware calibration, or
  permutation-aligned merging rather than naive averaging.
- Distillation from the bf16 model.
- Length or brevity training on the model's own shortest correct traces
  (scripts exist at `08_generate_traces.py` and `09_brevity_sft.py`, never run).
- Budget-forced termination — injecting `</think>` before the cap to convert a
  truncation into an answer.
- Logit penalties on hesitation markers, or baking such a penalty into the
  weights via a sparse delta on an untied head.
- Sparsity of any kind, including 2:4.
- Mixed precision chosen by a sensitivity metric rather than by hand.
- Ranking candidates by KL divergence to the bf16 teacher instead of by running
  the full generation gate.
- Entropy coding of the stored weights.
- The `holdout` tier has never been run, by design.

---

## 9. Where to look in the repository

`github.com/safffrron/eai-math-kislay` (private).

| file | what it is |
|---|---|
| `CHECKPOINT-1.md` | setup, methodology, the first quantization ladder |
| `CHECKPOINT-2.md` | the frontier and the first round of corrections |
| `CHECKPOINT-3.md` | the current state, written to be read cold |
| `PLAN.md` | workstreams, arithmetic, decision log |
| `RESULTS.md` | one row per checkpoint — generated |
| `EXPERIMENTS.md` | the search as a tree, including withdrawn conclusions — generated |
| `src/eaimath/` | quantization, sharing, packing, evaluation, ledger |
| `scripts/` | numbered entry points plus `status.py`, `plan_configs.py` |

The checkpoint documents are internal working notes. The submitted report has a
strict no-AI policy and is written by hand.
