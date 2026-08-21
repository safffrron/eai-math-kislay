# Weekly checkpoint 2 — submission decision

Status: **ROUND-23 EVIDENCE COMPLETE; C PACKAGING DECISION PENDING**

Enrollment: `25M2111`

Base model: `Qwen/Qwen3.5-4B`

This document will be frozen after the Week-2 submission. Research history is
kept separately in `CHECKPOINT-7.md`; this file records only the matched final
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
This does not mutate the precommit, but it must be resolved explicitly before
packaging: protocol fidelity favors Week-1 C; cross-year robustness favors R18
C. No model has been uploaded or submitted from this result yet.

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

## Precommitted 40% representation

- candidate: `c_w01_block64`
- format: physical block-adaptive mixed-precision artifact, row block 64
- exact charged bytes: 3,350,387,629
- margin below conservative ceiling: 9,612,371 bytes
- artifact SHA-256:
  `662c5d2d170b18e23297b27fc0099831f1dcce1c836109d0e5d45dd85ff37d09`
- checkpoint: `.929` accuracy, `.957` parse, `.046` truncation, `.974`
  accuracy when finished
- holdout: `.492` accuracy, `.540` parse, `.460` truncation, `.912`
  accuracy when finished
- clean reconstruction: PASS; 427 text tensors restored and 297 excluded
  tensors zeroed through the standard artifact path

### 40% robustness challenger requiring a decision

`c_r18_tail` is 3,359,426,040 bytes with 573,960 bytes of disk margin and
SHA-256
`fce48abc65e13f86308f6886417c640fb72ea6b48389818b75574221f5717dd0`.
It ties below the checkpoint winner at `.918` but scores `.603` on holdout,
with the paired-significant 8/1 advantage described above. If it is used, the
weekly checkpoint must record a transparent post-holdout override rather than
pretending it was the precommitted winner.

## Submission repositories

The dedicated repository remains
`https://github.com/safffrron/CS6013`. Week-2 paths and Hugging Face repositories
will follow the required names after winners are fixed:

```text
25M2111/Week02/Track1_20/Submission01
25M2111/Week02/Track2_20/Submission01
25M2111/Week02/Track1_40/Submission01
25M2111/Week02/Track2_40/Submission01

safffrron/25M2111-Week02-Track1-20-Submission01
safffrron/25M2111-Week02-Track2-20-Submission01
safffrron/25M2111-Week02-Track1-40-Submission01
safffrron/25M2111-Week02-Track2-40-Submission01
```

Track 2 may reuse the Track 1 artifact at the same target, with an explicit
packed-kernel realization explanation. Exact Git commit, HF revisions, hashes,
form response and receipt remain pending.

## Freeze checklist

- [x] Round-23 all-protocol evidence collected and analyzed
- [x] machine-selected per-band winners match the precommit
- [x] compact representation files hash-verified
- [ ] TA-facing conversion API and root `code.py` tested from a clean clone
- [x] all five compact checkpoints restored to ordinary BF16 and evaluated
- [ ] smoke generation and evaluator invocation pass
- [ ] exact GitHub and Hugging Face URLs recorded
- [ ] public/private collaborator requirements verified
- [ ] form receipt recorded
- [ ] submitted repository revisions frozen
