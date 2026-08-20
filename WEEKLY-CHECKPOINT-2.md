# Weekly checkpoint 2 — submission decision

Status: **PENDING ROUND-23 EVIDENCE**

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

Pending `python scripts/68_collect_round23.py` output.

## Selected 20% representation

Pending matched evidence.

- candidate: pending
- exact charged bytes and margin: pending
- physical file hashes: pending
- checkpoint/holdout metrics: pending
- clean BF16 reconstruction: pending
- independent smoke/evaluation command: pending

## Selected 40% representation

Pending matched evidence.

- candidate: pending
- exact charged bytes and margin: pending
- physical file hashes: pending
- checkpoint/holdout metrics: pending
- clean BF16 reconstruction: pending
- independent smoke/evaluation command: pending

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

- [ ] Round-23 all-protocol evidence collected and analyzed
- [ ] per-band winners match the precommit
- [ ] compact representation files hash-verified
- [ ] TA-facing conversion API and root `code.py` tested from a clean clone
- [ ] compressed checkpoint restored to ordinary BF16 in a clean environment
- [ ] smoke generation and evaluator invocation pass
- [ ] exact GitHub and Hugging Face URLs recorded
- [ ] public/private collaborator requirements verified
- [ ] form receipt recorded
- [ ] submitted repository revisions frozen
