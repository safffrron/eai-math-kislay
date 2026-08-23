# Weekly checkpoint 2 — submission decision

Status: **WEEK-2 ARTIFACTS PUBLISHED AND FROZEN; FORM RECEIPT PENDING**

Enrollment: `25M2111`

Base model: `Qwen/Qwen3.5-4B`

This document will be frozen after the Week-2 submission. Research history is
kept separately in `../checkpoints/CHECKPOINT-7.md`; this file records only the matched final
bake-off, selected physical representations, clean reconstruction tests, and
submitted URLs.

## Precommitted roster and rule

| candidate | target | charged bytes | role |
|---|---:|---:|---|
| `b_r18_jsd` | 20% | 1,657,231,034 | best observed B |
| `b_r13_base` | 20% | 1,626,680,806 | robust adapter-free B |
| `c_r18_tail` | 40% | 3,359,426,040 | best observed C |
| `c_r16_raw` | 40% | 3,350,409,198 | robust physical C |
| `c_w01_block64` | 40% | 3,350,387,629 | previously submitted fallback |

All five use `max_new_tokens=32768` and `repetition_penalty=1.20` on gate
(n=100), checkpoint (n=560), and holdout (n=63). Within each target, selection
uses checkpoint accuracy, then lower truncation, higher
accuracy-when-finished, smaller charged bytes, and frozen roster order. The
selection file must exist before holdout. Holdout is descriptive and cannot
change the winner.

The immutable machine-readable records will be:

```text
experiments/weekly/week02/selection-precommit.json
experiments/weekly/week02/evidence.json
```

## Final all-protocol evidence

Round 23 completed 28/28 stages in 4h10m on three RTX 6000 Ada GPUs. Every
representation passed physical validation and clean BF16 restoration. The
selection precommit was written after checkpoint and before holdout.

| candidate | target | gate acc | checkpoint acc | holdout acc | checkpoint trunc | holdout trunc |
|---|---:|---:|---:|---:|---:|---:|
| **`b_r18_jsd`** | 20% | .880 | **.871** | .444 | .055 | .270 |
| `b_r13_base` | 20% | **.910** | .850 | **.460** | .068 | .238 |
| `c_r18_tail` | 40% | .940 | .918 | **.603** | .064 | .302 |
| `c_r16_raw` | 40% | **.970** | .918 | .524 | .054 | .349 |
| **`c_w01_block64`** | 40% | .960 | **.929** | .492 | **.046** | .460 |

The immutable precommit selects `b_r18_jsd` and `c_w01_block64`. B's
checkpoint contrast is 33 selected-only versus 21 base-only answers
(`p=.133674`); its holdout is tied 9/10 (`p=1.0`). C's checkpoint selection is
not decisive: Week-1 versus R18 is 22/16 (`p=.417692`) and versus R16 is 21/15
(`p=.405032`).

The C holdout is a material warning. R18 beats the frozen Week-1 selection
eight-to-one on paired holdout flips (`p=.039062`) and `.603→.492` overall.
This does not mutate the precommit. The final human submission decision is an
explicit post-holdout override to `c_r18_tail`: the checkpoint gap is small and
not statistically decisive, while the cross-year paired holdout advantage is
significant and directly addresses the distribution shift expected in TA
evaluation. The precommit and override are both retained so the audit trail is
not rewritten after seeing holdout.

## Selected 20% representation

- candidate: `b_r18_jsd`
- format: exact R13 W3/W4/W8 `.ptz` plus retained 30k IDs and rank-8
  grouped-JSD LoRA residual
- exact charged bytes: 1,657,231,034
- margin below conservative ceiling: 25,168,966 bytes
- base artifact SHA-256:
  `2b63ba3af765f54baf78536c0b46b4a8ccf9f6ac2b294001b7653e9069410091`
- vocabulary IDs SHA-256:
  `3b4ad01e01b0f72d05c92ae00c4457adc2a85b1d80749837b980039cf107a9a2`
- checkpoint: `.871` accuracy, `.957` parse, `.055` truncation, `.921`
  accuracy when finished
- holdout: `.444` accuracy, `.794` parse, `.270` truncation, `.609`
  accuracy when finished
- clean reconstruction: PASS; base restored from compact artifact and the
  retained adapter merged with `safe_merge=True`

## Selected 40% representation

- candidate: `c_r18_tail`
- format: physical block-adaptive mixed-precision artifact, row block 64,
  answer-tail-Fisher successive refinement
- exact charged bytes: 3,359,426,040
- margin below conservative ceiling: 573,960 bytes
- artifact SHA-256:
  `fce48abc65e13f86308f6886417c640fb72ea6b48389818b75574221f5717dd0`
- checkpoint: `.918` accuracy, `.943` parse, `.064` truncation, `.975`
  accuracy when finished
- holdout: `.603` accuracy, `.698` parse, `.302` truncation, `.864`
  accuracy when finished
- clean reconstruction: PASS through the standard physical artifact path

### Recorded selection override

The frozen checkpoint-only rule chose `c_w01_block64` at `.929`; R18 scored
`.918`. After reviewing the sealed 2026 holdout, the submission owner chose
R18 at `.603` over Week-1 at `.492`, with eight R18-only versus one Week-1-only
answer (`p=.039062`). This is deliberately recorded as using the holdout as
validation for a cross-year robustness decision. It is not presented as the
machine-precommitted winner.

## Submission repositories

The dedicated repository remains
`https://github.com/safffrron/CS6013`.

| submission | GitHub | Hugging Face frozen revision |
|---|---|---|
| Track 1 / 20% | `25M2111/Week02/Track1_20/Submission01` | `7724aa2ba5f608b2ba65ee4ba74d4d044124bf58` |
| Track 2 / 20% | `25M2111/Week02/Track2_20/Submission01` | `134d10ef5df04e376fc43b957e51e4ff2351337d` |
| Track 1 / 40% | `25M2111/Week02/Track1_40/Submission01` | `7dd5bb36d059c2c7c22a0652150f923f5a4b4a46` |
| Track 2 / 40% | `25M2111/Week02/Track2_40/Submission01` | `30270971c11a2d209908dd0e0f65f46ffae331fd` |

Track 2 reuses the byte-identical Track 1 artifact at each target. Its
documentation explains packed WnA16 execution, compact vocabulary projection,
and (for 20%) additive low-rank CUDA execution without claiming that the
submitted BF16 evaluator already measures those kernels. Exact published Git
submission commit: `289421f82bb13d4b188a2149db38f5c46b49d2f8`
(merged via `safffrron/CS6013#1`) and immutable tag:
`week02-submitted-2026-08-21`. The Hub uploader reported required-payload PASS
for all four public repositories. The base artifact, vocabulary IDs and C
artifact hashes exactly match the frozen values above. Only the form response
and receipt remain external to the repository.

## Freeze checklist

- [x] Round-23 all-protocol evidence collected and analyzed
- [x] machine-selected per-band winners match the precommit
- [x] compact representation files hash-verified
- [x] all four TA-facing root `code.py` APIs tested from clean generated folders
- [x] all five compact checkpoints restored to ordinary BF16 and evaluated
- [x] exact compact artifacts restored and evaluated in the Round-23 clean bake-off
- [x] exact GitHub and Hugging Face URL names frozen
- [x] GitHub is private; collaborators `HasmitaKurre` and `lavinianongbri` verified
- [ ] form receipt recorded
- [x] GitHub merge commit and all four final Hugging Face revisions frozen
