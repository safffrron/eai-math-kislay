# Checkpoint 5 — learned priors and local allocation; week-1 Track-1 selection

> Internal working documentation, not the submitted report. The course forbids
> AI involvement in the report PDF; this file preserves measured facts so the
> report can be written independently. Checkpoints 1–4 are frozen prior states.
> This checkpoint covers rounds 11–14 and the week-1 form clarification.

> **PINNED.** Scores below are generation-based at a 32,768-token cap and
> repetition penalty 1.20. The n=560 checkpoint tier, not a small gate, selects
> frontiers. The Track-1 form interpretation is user-reported and should be
> checked against its exact wording before the final upload.

> **POST-CHECKPOINT CORRECTION — AUGUST 14.** A later TA clarification allowed
> any or all targets and one Track 1 plus one Track 2 model of the same target
> per form response. Week 1 ultimately submitted both B/20% and C/40% to both
> tracks. The selection narrative below is retained as the frozen state before
> that clarification; see `WEEKLY-CHECKPOINT-1.md` for the final record.

---

## 1. Frontier at this checkpoint

| Bucket | Band | candidate | charged/physical size | n=560 accuracy | parse | truncation | verdict |
|---|---|---|---:|---:|---:|---:|---|
| **A** | ≤0.84 GB | — | — | — | — | — | no viable candidate |
| **B** | 0.84–1.68 GB | R13 W3/W4/W8 + short2500 + predictor + zlib | **1.626481790 GB** | **.879** | .970 | .037 | viable lower-band challenger |
| **C** | 1.68–3.36 GB | R14 short2500 block-64 activation allocation | **3.349966080 GB** | **.929** | .961 | .046 | week-1 Track-1 selection |

BF16 is .940, so C is about six answers behind the reference over 560
problems. B is five percentage points below C. A has no nonzero generation
accuracy and is not a rational week-1 entry despite its larger band bonus.

The C=.929 versus prior C=.923 difference is only roughly three to four
problems. It is the best observed score, but a paired flip comparison or repeat
sensitivity seed is still required before calling that small mechanism gain
statistically settled.

---

## 2. Submission-rule correction

The project previously assumed three Track-1 submissions per week, one in each
band. The week-1 form instead presents A, B, and C as **alternative compression
choices for one Track-1 model**. Lower bands earn more points, while accuracy
earns more points within the chosen band. The size-band point gaps are not
disclosed.

That changes resource allocation:

1. Do not optimize all three bands as if all three will be submitted.
2. Choose C for week 1 because it has the lowest model-risk score: .929 versus
   B=.879 and no viable A.
3. Retain B rather than deleting it. It may become preferable if the leaderboard
   or later instructions reveal a sufficiently large 20%-versus-40% bonus.
4. Pause A as a submission priority. Its next technical premise remains global
   reasoning-aware distillation, but zero accuracy cannot compensate for an
   unknown bonus.

If the final score were simply `accuracy × band_factor`, B would require a
factor more than `0.929 / 0.879 = 1.057` times C's to offset its accuracy gap.
The real scoring formula may not be multiplicative; this is a decision threshold,
not a claim about the undisclosed rubric.

---

## 3. Round 11 — training-free Bucket A closes

Round 11 screened 12 cold-start candidates: two calibrated 2-bit GPTQ controls,
three ternary allocations, two binary-plus-sparse-residual allocations, and
five residual vector-codebook representations. Every row stopped at n=12.

All ten nominal A representations scored 0/12 with zero parse. The important
diagnostic was that `vq15_uniform` finished 11/12 and
`vq1_mlp_protect_gdn` finished 7/12 while answering none correctly. Below the A
limit the failure is reasoning, not merely the 32k termination cap. Cold scalar,
sparse-residual, and vector-codebook search was closed.

---

## 4. Round 12 — the learned source transfers to B and C

The short2500 completion adaptation was the first learned mechanism to improve
both viable bands on the full checkpoint suite:

| candidate | prior | Round 12 | change |
|---|---:|---:|---:|
| C `m5l6a8e4` | .905 | **.916** | +.011 |
| physical B | .787 | **.834** | +.047 |

The 701,760-byte token-string predictor improved the matched B model from .814
to .834. Balanced6000, Paro, Hadamard, gauge balancing, and all A cold/recovery
rows failed to beat the relevant controls. Exact zlib auditing found about
101.18 MB of recoverable B bytes, which earned physical reinvestment.

---

## 5. Round 13 — task-aware allocation and physical B

Short-source activation-weighted allocation moved C from .916 to **.923**; its
matched weight-MSE allocator scored .914. The same activation objective lost on
the original source (.902 versus .907), so the gain is an interaction between
the learned brevity prior and the allocation objective.

Physical zlib coding then funded a W3 MLP/W4 GDN/W8 full-attention B artifact:

| quantity | value |
|---|---:|
| physical bytes | **1,626,481,790** |
| lossless saving | **164,461,394** |
| n=560 accuracy | **.879** |
| parse / truncation | .970 / .037 |

This remains the B frontier. More input rows helped less than body precision.
Every Round-13 A representation again failed the n=12 gate, closing
activation-weighted ternary, sigma-delta, and rank-4/rank-8 structured residuals.

---

## 6. Round 14 — C improves; B capacity and local GSQ close

### C block allocation

| block rows | selector bytes | charged bytes | accuracy | parse | truncation |
|---:|---:|---:|---:|---:|---:|
| **64** | 17,664 | 3,349,966,080 | **.929** | .961 | .046 |
| 16 | 70,656 | 3,349,992,448 | .925 | .961 | .046 |
| 4 | 282,624 | 3,349,999,616 | .921 | .954 | .048 |

Moderate locality works, while progressively finer sensitivity allocation does
not. Block 64 is selected. The likely explanation is estimation noise or byte
fragmentation below the scale supported by 32 sensitivity traces, but the small
score gaps require paired confirmation.

### B entropy reinvestment

W9 attention scored .868, 60k-W4 input scored .866, and 160k-W2 input scored
.855. None beat .879. The 100k-W3, W10, and W11 files exceeded the conservative
physical ceiling and were rejected before generation. Entropy coding remains a
valid storage mechanism; simply spending more capacity on vocabulary or
attention is closed.

### A learned GSQ

| candidate | projected bytes | accuracy | parse | truncation | interpretation |
|---|---:|---:|---:|---:|---|
| four-level 2-bit control | 1,035,007,552 | .000 | .583 | .667 | coherent improvement, outside A, still wrong |
| ternary | 828,896,832 | .000 | .000 | 1.000 | in-band collapse |
| binary | 589,362,752 | .000 | .000 | 1.000 | in-band collapse |

Layer-local GSQ improves four-level coherence relative to cold 2-bit controls,
but it does not recover reasoning and cannot fit A. Local layer-output MSE is
closed as the training objective. Global teacher distillation and progressive
mixed 1/2-bit annealing remain a materially different future A premise.

---

## 7. What worked and what did not

### Adopted mechanisms

- repetition penalty 1.20;
- calibrated GPTQ instead of RTN;
- short2500 completion adaptation;
- token-string predictive embedding reconstruction;
- exact lossless physical storage;
- activation-aware bit allocation;
- row-block-64 local allocation.

### Closed under the tested premise

- low-bit RTN;
- hard sharing and anchor-plus-low-rank deltas without progressive training;
- training-free ternary/binary/sparse/vector-codebook A;
- ordinary post-projection MLP LoRA;
- Hadamard, gauge, sigma-delta, and structured-residual recovery;
- more B input rows or attention bits as capacity-only improvements;
- local GSQ binary/ternary training as an A recovery objective.

Full mechanism history is in `TECHNIQUE-RETROSPECTIVE.md`.

---

## 8. Week-1 Track-1 submission recommendation

Submit the Round-14 Bucket-C block-64 model, subject to final artifact and form
validation.

Before pressing submit:

1. paste or archive the exact form wording and required fields;
2. confirm whether size means charged compressed representation, uploaded file,
   Hugging Face repository, or restored BF16 checkpoint;
3. measure the exact accepted object—C has only **33,920 bytes** of margin under
   the 3.35 GB experimental budget;
4. verify the decompressor/model loader from a clean checkout;
5. confirm the required model identifier, permissions, and deadline;
6. record any evaluator-controlled generation settings. The working assumption
   remains 32,768 max new tokens and rp=1.20, but the form may supersede it.

The supplied starter evaluator later confirmed that it imports a `code.py` with
`convert_from_hf_checkpoint` and `convert_to_hf_checkpoint`, then prints both
on-disk compressed bytes and compressed tensor-payload bytes before restoring
BF16. It did **not** resolve which size determines the band. Round-14 C is still
an expanded BF16 quality checkpoint plus analytical representation; a physical
block-adaptive artifact and end-to-end starter-evaluator proof are mandatory
before upload.

Do not substitute the older .950 n=100 gate result for the n=560 evidence. The
submission estimate is .929 on the fixed checkpoint suite.

---

## 9. Post-submission priority

1. Harden C with paired flips, a repeated sensitivity seed, and exact physical
   artifact validation.
2. Preserve B=.879 as the lower-band option until week-1 scoring reveals the
   value of the 20% band.
3. Continue C/B accuracy work rather than spending the next long round on A.
4. Reopen A only if its bonus becomes strategically compelling or a global
   distilled four-level control obtains nonzero generation accuracy.

Checkpoint 5 freezes the project immediately before the first weekly submission.
