# Checkpoint 3 — bucket C validated, buckets A and B mapped

> Internal working documentation, not the submitted report. The course forbids AI
> involvement in the report PDF; this exists so the findings sit in one place when
> you write it by hand. [CHECKPOINT-1.md](CHECKPOINT-1.md) covers setup and the
> first quantization ladder, [CHECKPOINT-2.md](CHECKPOINT-2.md) the frontier and
> the corrections up to round 5. This covers rounds 6 and 7.

> **PINNED.** The baseline was re-measured (§8) and the ledger's old reference
> retired: bf16 is **0.940 at `repetition_penalty=1.20`**, not 0.950 at 1.10.
> Every number below is now traceable to a run directory.

---

## 0. Terms used here

| term | meaning |
|---|---|
| **RTN** | round-to-nearest — the simplest way to quantize: snap each weight to the closest representable value. Needs no data. It is a floor, not a good method. |
| **GPTQ** | a *calibrated* quantizer: it runs example data through the model and compensates each rounding error using the errors already made. Same bits, far less damage. |
| **QAT** | quantization-aware training — train the model while simulating the rounding, so it learns weights that survive it. |
| **truncation** | the model hit the 32,768-token generation cap before finishing. Scores zero regardless of how good the reasoning was. |
| **`acc \| finished`** | accuracy counting only problems the model actually finished. Separates "cannot reason" from "ran out of budget". |
| **GDN** | Gated DeltaNet, the linear-attention layers — 24 of this model's 32 layers, 24% of its parameters. |
| **gate / checkpoint tier** | our two eval sets. `gate` is 100 hard MATH-500 problems, run on every recipe. `checkpoint` is 560 problems including AIME and HMMT, run before a submission. |

---

## 1. Where we ended up

| Bucket | Band | Best | Size | gate | checkpoint (n=560) |
|---|---|---|--:|--:|--:|
| **A** | ≤0.84 GB | — | — | — | nothing viable |
| **B** | 0.84–1.68 GB | `all3` | 1.65 GB | 0.000 | — |
| **C** | 1.68–3.36 GB | **`m5l6a8e4`** | **2.86 GB** | **0.950** | **0.905** |

Bucket C is finished and validated. `m5l6a8e4` — MLP at 5 bits, GDN at 6, full
attention at 8, embeddings at 4 — scores **exactly what the uncompressed model
scores** on our gate set, at 2.94× compression, generating *fewer* tokens than
bf16 does.

Buckets A and B remain empty, but round 7 changed them from "unexplored" to
"mapped": we now know precisely which doors are closed and which single door is
left.

---

## 2. Bucket C holds up on 560 problems — and the aggregate lies

The gate set is 100 problems, so two configs tying at 0.950 there tells us
nothing about which to submit. The `checkpoint` tier (560 problems, including
AIME 2025 and HMMT February 2025) was run to break the tie:

| config | size | aime25 | hmmt_feb25 | math500 | overall |
|---|--:|--:|--:|--:|--:|
| **`m5l6a8e4`** | 2.86 GB | **0.633** | **0.500** | 0.946 | 0.905 |
| `m5l6a8e8` | 3.18 GB | 0.533 | 0.433 | **0.964** | **0.912** |

**The overall column reverses the per-set result.** The larger model wins
overall by 0.7 points — and loses the hard tail by 5 problems out of 60. MATH-500
is 89% of the tier, so it drowns out the two contest sets entirely.

Since the graded benchmark is described as not available in the public domain and
is presumably competition-style, AIME and HMMT are the better proxy. **Submit
`m5l6a8e4`** — it also carries 0.5 GB of margin against the unresolved question
of whether size is measured on disk (§6).

Caveat, stated honestly: 5 problems out of 60 is inside noise at that sample
size. The claim is not "the smaller model is better"; it is "there is no evidence
the extra 0.32 GB buys anything on the problems that matter, and it costs margin."

### The hard tail is a budget problem, not a reasoning problem

Splitting `m5l6a8e4` by set and computing `acc | finished`:

| set | accuracy | truncation | `acc \| finished` |
|---|--:|--:|--:|
| aime25 | 0.633 | 0.367 | **1.000** |
| hmmt_feb25 | 0.500 | 0.467 | 0.938 |
| math500 | 0.946 | 0.042 | 0.987 |

**On AIME 2025 it answered 19 of 19 correctly — everything it finished.** All 11
losses are truncations. Its score on that set is set entirely by the 32,768-token
cap, and not at all by its ability to do the mathematics.

That is the single most actionable number in this checkpoint. It means the next
gain in bucket C costs zero bytes: force the model to stop thinking at ~28k
tokens and commit to an answer, converting a guaranteed zero into a guess
(PLAN.md W4).

It also answers a question worth recording: **thinking tokens cannot be
"hidden" to save budget.** In an autoregressive model the reasoning *is* the
token sequence — there is no separate scratchpad. Suppressing the `<think>` block
from the final answer conceals the cost without avoiding it.

---

## 3. Round 7 — five ways into buckets A and B, all closed

An 11-run overnight sweep, ~6 GPU-hours, designed so each phase would be worth
running regardless of what the previous one found.

| what we tried | result | verdict |
|---|---|---|
| 3-bit MLP, everything else healthy, rp=1.20 | **0.300** (2.61 GB) | damaged, **not dead** |
| the same weights at rp=1.35 | 0.030 | over-penalised |
| 3-bit MLP **and** 3-bit GDN | 0.000 | GDN is what ends it |
| group size 64 at 3 bits | 0.000 | finer groups do not help |
| repetition penalty 1.30 / 1.40 / 1.50 on `all3` | 0.000, 0.000, 0.000 | decoding exhausted |
| 2× and 4× MLP layer sharing, no recovery training | 0.000, 0.000 | needs training, at any factor |

### The one encouraging number

Dropping MLP from 4 bits to 3, holding everything else healthy, costs **62
points** (0.920 → 0.300) — severe, but far from the collapse rounds 1–4 implied.

That matters because of *where 0.300 sits*. The published recovery ladder for
3-bit on a reasoning model reads **RTN 10.41 → GPTQ 52.42 → +distillation 56.45 →
+RL 58.51**: a fivefold gain from changing the quantizer at identical bit-width.
A component sitting at 0.300 under the worst possible method is a plausible
candidate for that treatment. A component at 0.000 would not have been.

### Protect GDN, not MLP

`m3l6a8e8` (GDN at 6 bits) scores 0.300. `m3l3a8e8` (GDN at 3) scores 0.000. When
bits get scarce, GDN is the component to defend — which reverses the working
assumption from rounds 1–4, where GDN looked like the cheap thing to spend.

### Sharing needs training at any factor

Both 2× and 4× scored zero, so there is no gentle setting that survives naively
averaging learned blocks together. At 4×, truncation was only 0.46 — the model
finished half the problems and got **none** right, which is a different signature
from a model that rambles, and tells us the damage is structural. The
recovery-training budget for bucket A is therefore "everything", as the
loop-aware-calibration literature predicts.

**Net effect: bucket B has exactly one route left** — a calibrated quantizer, then
QAT — and it now starts from a measured 0.300 rather than from zero.

---

## 4. Two of our four laws needed correcting

Both corrections came from round 7, and both matter more than the results that
prompted them.

### L1 has a floor at ~2 GB

We had `accuracy ≈ (1 − truncation) × acc|finished` with `acc|finished` near 1.0,
and summarised it as **"compression breaks termination, not reasoning."** Round 7
found where that stops.

Driving `all3` (1.65 GB) with stronger anti-repetition:

| penalty | truncation | mean tokens | accuracy |
|--:|--:|--:|--:|
| 1.10 | 0.980 | 32,120 | 0.000 |
| 1.40 | 0.900 | 29,835 | 0.000 |
| **1.50** | **0.660** | **24,786** | **0.000** |

The decoding worked exactly as designed — a third fewer truncations, 23% shorter
chains — and bought **nothing**. A third of problems now finish and none are
right, so `acc | finished` has gone from ~1.0 to zero.

Above ~2 GB the reasoning survives and only termination breaks, which is why
decoding was worth ~30 points. Below it the reasoning itself is gone. **This kills
decoding and brevity training as levers for bucket B**, since both assume a model
that reasons correctly and fails to stop. Both remain valid for bucket C.

### L2 is a peak, not a ramp

We recorded "the optimal repetition penalty rises with compression" from three
configs that moved 1.10 → 1.20. It does not keep rising: identical `m3l6a8e8`
weights score **0.300 at rp=1.20 and 0.030 at rp=1.35**. Over-penalising a
damaged model costs 27 points.

The correct rule is "retune per config" — not "raise it as you compress."

---

## 5. Measurement bugs, and what they cost

Four this round. They are listed because three of them silently produced
plausible-looking numbers, which is the failure mode that actually threatens a
project like this.

| bug | what it produced | cost |
|---|---|---|
| Vocabulary probe read `generated_text`; the field is `response` | keep-set built from problem statements only (~4k tokens), so the model was restricted to a vocabulary that could not express its own reasoning. Scored 0.010 at 99% truncation. | 2 wasted runs; **the vocabulary question is still unanswered** |
| Ledger records keyed by recipe, ignoring the eval suite | the checkpoint-tier tie-break overwrote the gate records — 0.950 on 100 problems replaced by 0.905 on 560 different ones | recoverable; `rebuild_records.py` restores from run directories |
| `ROUND.md` truncated on every sweep | a round with several sweeps kept only whichever finished last | 4 of 5 phase tables lost from the summaries (the underlying data survived) |
| Hardcoded gate-tier `bf16 (ref)` row printed under every table | invites reading 0.905-on-560 as "45 points below baseline" against a baseline measured on a different 100 problems | none yet — caught on sight |

Two smaller ones caught before they cost anything: `CUDA_VISIBLE_DEVICES` does
not nest, so the GPU flag would have silently taken a neighbour's card on the
shared box; and `plan_configs.py`'s closed-form sharing fraction understated
bucket A by 24 MB, which was the difference between "inside the band" and
outside.

**The lesson worth carrying into the report:** every one of these produced a
number that looked like a result. None of them announced themselves. The defences
that worked were cross-checks that did not depend on the thing being checked —
counting records against expected runs, recomputing sizes from the code that
implements them, and re-deriving results from run directories.

---

## 6. What is next, per bucket

**Bucket C — submit, then spend nothing.** `m5l6a8e4` at 2.86 GB. The only
remaining gain is budget-forced termination (§2), which costs zero bytes and
targets the 37–47% truncation on the contest sets where `acc | finished` is
0.94–1.00.

**Bucket B — GPTQ, then QAT.** Everything else is measured and closed. The target
recipe is `m3l3a8e8` with a trimmed vocabulary at 1.67 GB, but round 7 says GDN
cannot go to 3 bits, so the real target is closer to `m3l6a8e8` + a 32k
vocabulary — which needs the vocabulary work redone properly first.

**Bucket A — recovery training is the whole problem.** 8× MLP sharing +
`m3l3a4e4` + 32k vocabulary fits at 791 MB, but sharing scores zero untrained at
any factor. Nothing here is worth attempting before bucket B's quantizer works.

---

## 7. Open questions for the instructor

Unchanged from checkpoint 2, and question 2 has become the most urgent — the
vision tower and MTP head are **0.67 GB** sitting in the checkpoint folder,
never loaded by the text model and excluded from our scored size. If graders
weigh the directory, `m5l6a8e4` is 3.53 GB and outside band C.

| # | Question | Stake |
|---|---|---|
| 1 | What sampling settings does the eval use? | ~30 points |
| 2 | **Is size measured on disk or analytically?** | **0.67 GB — decides whether our bucket C entry is even in the band** |
| 3 | Denominator 8.41 GB (text-only) or 9.31 GB (full repo)? | every ceiling moves ~11% |
| 4 | May a different base checkpoint be submitted? | a trimmed 4-bit Qwen3-1.7B-thinking is 733 MB at AIME24 44.2 / MATH-500 92.1 |
| 5 | Is the 32k cap per-generation or pooled? | decides whether budget reallocation across problems exists |

---

## 8. The one thing blocking this checkpoint

Running `scripts/status.py` over all 51 runs surfaced three classes of
inconsistency. Two are understood and harmless; the third is not.

**Understood — the g=64 directories.** Three round-3 run directories
(`quant_gate_m4l8a16e4`, `_m4l8a8e4`, `_m4l8a8e8`) contain the *g=64* results,
because those sweeps ran before `variant_tag` existed and wrote into the g=128
directories. The ledger holds the correct g=128 values; the directories are
mislabelled. `rebuild_records.py` now detects this via each record's stored
`run_name` and refuses to "repair" from them — reading the directory as truth
would have destroyed three correct measurements.

**Understood — the bucket C clobber.** The checkpoint-tier tie-break ran on an
old checkout and overwrote the gate records for `m5l6a8e4`/`m5l6a8e8`.
Recoverable from the run directories, which survive.

**Was not understood — the bf16 baseline. Now resolved, and the ledger was
wrong.** The old reference row claimed 0.950 / truncation 0.050 at
`repetition_penalty=1.10` and had **no run directory**. Re-measuring both
settings settled it:

| setting | old ledger | decoding sweep | **re-measured** |
|---|--:|--:|--:|
| greedy, no penalty | 0.620 | 0.620 | — |
| rp = 1.10 | **0.950** | 0.820 | **0.900** |
| rp = 1.20 | — | 0.900 | **0.940** |

**bf16 peaks at 1.20, not 1.10.** The untraceable 0.950 was the outlier of three
measurements at that setting, and it has been retired in favour of
`bf16_rp120`, which a run directory produces.

Three consequences:

1. **L2 is restated, not merely corrected.** "The optimal penalty rises with
   compression" was anchored on bf16 = 1.10 against quantized = 1.20. bf16 also
   peaks at 1.20, so nothing rises. The finding is simpler and better supported:
   **rp ≈ 1.20 is this model's optimum at every compression level we have
   measured**, 1.10 was a bad default, and pushing past ~1.2 is expensive
   (m3l6a8e8 loses 27 points at 1.35).
2. **The decoding win is ~+30 points, not +33** — greedy 0.620–0.680 against
   0.940. Still larger than any compression decision we have made.
3. **"Bucket C equals bf16" survives, and is now traceable**: 0.950 against
   0.940, inside the noise floor.

One unplanned confirmation: `bf16_rp110` returned **0.900 / 0.070 / 10,974
tokens** — identical to `w16` on all three metrics. The quantize → save → reload
path is lossless to four figures, which is a stronger check than we had before.

Until then this document is accurate about compression and provisional about the
baseline it is measured against.

### How the baseline drifted in the first place

`02_baseline_eval.py` scored runs but never wrote a ledger record — only
`06_quant_sweep.py` did. So every baseline number reached `RESULTS.md` by some
path other than the run that produced it, and nothing checked that the two
agreed. It now takes `--record-as`, which closes that gap.

---

## 9. Runbook to pin this checkpoint

Everything below is local except step 1. Run in order; step 6 is the gate.

**1 — re-measure the baseline** (~15 min each). Both settings, because the
disagreement is about *which* is optimal, not just what the number is. Try it
offline first: the dataset and model are cached from previous runs, so the Hub
call may not be needed.

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python scripts/02_baseline_eval.py \
    --backend vllm --datasets gate --repetition-penalty 1.10 \
    --run-name bf16_recheck_rp110 --record-as bf16_rp110 --round r00_baseline
```

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python scripts/02_baseline_eval.py \
    --backend vllm --datasets gate --repetition-penalty 1.20 \
    --run-name bf16_recheck_rp120 --record-as bf16_rp120 --round r00_baseline
```

**2 — restore the records the tie-break overwrote.** Inspect, then apply.

```bash
python scripts/rebuild_records.py
```

```bash
python scripts/rebuild_records.py --apply
```

**3 — relabel the four g=64 directories.** Inspect, then apply.

```bash
python scripts/fix_g64_dirs.py
```

```bash
python scripts/fix_g64_dirs.py --apply
```

**4 — retire the invalid vocabulary probe rows**, which measure a bug rather
than a vocabulary.

```bash
rm -rf experiments/records/m5l6a8e4_rp12_v32k.json experiments/records/m5l6a8e4_rp12_v64k.json
```

**5 — rebuild the generated documents.**

```bash
python scripts/results.py && python scripts/render_tree.py
```

**6 — confirm.** This must report no problems before the checkpoint is pinned.

```bash
python scripts/status.py
```

Expected afterwards: no problems; the vocabulary runs flagged `INVALID` (a note,
not a problem); and a handful of records with no run directory on this machine,
which is normal for anything whose generations were pruned.

**7 — commit and push.**

```bash
git add -A && git commit -m "Pin checkpoint 3: bucket C validated, baseline re-measured" && git push
```

**8 — reconcile the laws with step 1.** If the recheck confirms bf16 peaks at
1.20 rather than 1.10, L2 loses its anchor and must be restated as "retune per
config" with no directional claim; the decoding win is then 0.620 → ~0.900
(+28 points, not +33); and "bucket C equals bf16" becomes "bucket C exceeds the
bf16 number we can reproduce", which needs saying carefully rather than
celebrating. If it confirms 0.950 at rp=1.10, the ledger was right and the
sampling-sweep directory is the stale artefact — in which case find out why
before trusting anything else in `r01_decoding`.
