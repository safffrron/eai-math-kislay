# Weekly checkpoint 1 — Track-1 submission record

**Status:** open; candidate roster frozen, final artifact and links pending

**Week:** 1

**Track:** 1

**Chosen band:** C / 20–40%

**Working submission:** `short_c_block64_activation`

**Decision commit:** `c16ef5088336541c2a4ca7889e1936081cfab4ed`

This is the operational record for the weekly submission. It is distinct from
`CHECKPOINT-5.md`, which freezes research conclusions. After submission this
file becomes immutable except for a clearly dated correction appendix and the
official evaluation result.

---

## 1. Evaluation tiers

| tier | contents | n | role |
|---|---|---:|---|
| **gate** | hard MATH-500 subset | 100 | fast experiment promotion |
| **checkpoint** | MATH-500 + AIME25 + HMMT Feb25 | 560 | weekly candidate ranking and selection |
| **holdout** | AIME26 + HMMT Feb26 | 63 | sealed final audit |

The gate is contained in the checkpoint data. For deterministic decoding, derive
its metrics from the same raw checkpoint generations rather than generating the
same problems twice. Preserve one prediction file per candidate/dataset and
derive every aggregate from those immutable rows.

### Holdout rule

Running five candidates on the same 63-problem holdout every week would turn it
into a validation set. The leakage-safe protocol is:

1. freeze the five-candidate roster;
2. evaluate all five on gate and checkpoint;
3. commit the selected submission before revealing holdout;
4. run holdout only on that selected artifact;
5. never change the submission because of its holdout result.

If all five must be reported on all three tiers, run the five holdouts only
**after** the submission choice is committed and label them descriptive audits.
Do not use them for selection, and do not repeatedly optimize future rounds
against those 63 results.

---

## 2. Frozen Bucket-C top five

Selected by existing n=560 accuracy before any weekly holdout is revealed.

| rank | candidate | round | charged size | prior n=560 | reason retained |
|---:|---|---:|---:|---:|---|
| 1 | `short_c_block64_activation` | 14 | 3,349,966,080 B | **.929** | empirical frontier; selected |
| 2 | `short_c_block16_activation` | 14 | 3,349,992,448 B | .925 | finer-allocation control |
| 3 | `short_c_activation` | 13 | 3,348,948,992 B | .923 | per-tensor activation control |
| 4 | `short_c_block4_activation` | 14 | 3,349,999,616 B | .921 | finest-allocation endpoint |
| 5 | `short2500_c_m5l6a8e4` | 12 | 2,857,428,992 B | .916 | fixed-recipe, margin-safe fallback |

The roster is not changed after weekly evaluation begins. Missing expanded
models are regenerated from their round recipes; no replacement candidate is
silently substituted because reconstruction is inconvenient.

---

## 3. Weekly evaluation matrix

Use repetition penalty 1.20 and max new tokens 32,768 unless the submission form
specifies evaluator-controlled settings. Record exact raw-generation paths and
hashes in the manifest below.

### Gate — n=100

| candidate | accuracy | parse | truncation | mean tokens | acc \| finished | raw SHA256 |
|---|---:|---:|---:|---:|---:|---|
| block64 | pending | pending | pending | pending | pending | pending |
| block16 | pending | pending | pending | pending | pending | pending |
| per-tensor activation | pending | pending | pending | pending | pending | pending |
| block4 | pending | pending | pending | pending | pending | pending |
| fixed `m5l6a8e4` | pending | pending | pending | pending | pending | pending |

### Checkpoint — n=560

| candidate | accuracy | parse | truncation | mean tokens | acc \| finished | paired flips vs selected | raw SHA256 |
|---|---:|---:|---:|---:|---:|---|---|
| block64 | .929 prior | .961 prior | .046 prior | 7,622 prior | .972 prior | reference | pending rerun |
| block16 | .925 prior | .961 prior | .046 prior | 7,551 prior | .968 prior | pending | pending rerun |
| per-tensor activation | .923 prior | .961 prior | .041 prior | 7,817 prior | .961 prior | pending | pending rerun |
| block4 | .921 prior | .954 prior | .048 prior | 7,363 prior | .968 prior | pending | pending rerun |
| fixed `m5l6a8e4` | .916 prior | pending | .052 prior | 7,805 prior | pending | pending | pending rerun |

Report per-dataset accuracy for MATH-500, AIME25, and HMMT Feb25 in addition to
the aggregate. For differences under two points, preserve paired correct/incorrect
flips and McNemar output; an aggregate rank alone is not a mechanism claim.

### Holdout — n=63

**Precommitted artifact:** `short_c_block64_activation`

**Selection commit SHA:** `c16ef5088336541c2a4ca7889e1936081cfab4ed`

| candidate | eligibility | accuracy | parse | truncation | mean tokens | acc \| finished | raw SHA256 |
|---|---|---:|---:|---:|---:|---:|---|
| block64 | selected final audit | pending | pending | pending | pending | pending | pending |
| other four | sealed by default | — | — | — | — | — | — |

If the optional descriptive five-model audit is explicitly approved, append it
after the precommitted row without changing the selected model.

---

## 4. Final selection record

### Why this band

Bucket C is selected because it scores .929 versus Bucket B=.879 and Bucket A
has no viable model. The lower-band point bonus is undisclosed. Under a simple
multiplicative score, B would need a band factor greater than 1.057 times C's
to offset the observed accuracy gap; the actual rubric remains unknown.

### Why this candidate

`short_c_block64_activation` is the best observed n=560 C result. It combines:

- the short2500 completion prior;
- activation-weighted sensitivity captured from disjoint verified traces;
- exact byte-constrained mixed allocation at output-row block size 64;
- 17,664 charged selector bytes;
- repetition penalty 1.20 and a 32,768-token working cap.

Its charged representation is 3,349,966,080 bytes, leaving only 33,920 bytes
under the 3.35 GB experimental budget. The actual object accepted by the form
must be measured independently before submission.

### Final decision

| field | value |
|---|---|
| chosen candidate | `short_c_block64_activation`, subject only to artifact/form compliance |
| chosen band | C / 20–40% |
| decision timestamp | 2026-08-13, before weekly holdout |
| decision Git commit | `c16ef5088336541c2a4ca7889e1936081cfab4ed` |
| approver | Kislay |
| changes after holdout? | must remain `no` |

---

## 5. Exact model and compression manifest

No field is inferred from a floating `main` branch after submission.

| field | exact value |
|---|---|
| base model | `Qwen/Qwen3.5-4B` |
| base HF revision | pending immutable commit |
| source adaptation | short2500 completion LoRA, merged before compression |
| source training data | 685 verified disjoint MATH-training traces |
| source training recipe | completion-only LoRA r16/alpha32, one epoch, lr 5e-5, seq 4096, max completion 2500 |
| compression allocator | activation-weighted exact knapsack |
| row block | 64 |
| offered precisions | MLP 4/5/6/8; GDN 5/6/8; full attention 8/12/16; embedding 4; protected tiny/recurrent tensors BF16 |
| selector bytes | 17,664 |
| charged representation | 3,349,966,080 bytes |
| declared form size | pending exact form definition |
| max new tokens | working value 32,768; evaluator control pending |
| repetition penalty | working value 1.20; evaluator control pending |
| tokenizer revision/hash | pending |
| compression artifact SHA256 | pending |
| decompressor/code SHA256 | pending |
| restored state hash or tensor digest | pending |
| dependency lock/hash | pending |
| clean-load smoke result | pending |

---

## 6. Submission repositories and immutable links

Use one dedicated submission repository with one branch per weekly entry. Also
create an immutable tag or release; a branch link alone can move after grading.
Pin the Hugging Face model to a commit hash rather than linking only to `main`.

| item | link/revision |
|---|---|
| research repository commit | pending |
| submission GitHub repository | pending |
| submission branch | pending; recommended `week-01-track1-c` |
| immutable Git tag/release | pending; recommended `week-01-track1-c-final` |
| Hugging Face repository | pending |
| Hugging Face commit/revision | pending |
| form response/archive | pending |

Recommended dedicated repository name, subject to the required visibility and
form wording: `eai-math-kislay-submissions`. Do not create it until public versus
private visibility and required ownership are confirmed.

---

## 7. Clean-room submission verification

Run from a clean clone, not the research working tree:

- [ ] clone the immutable submission tag/commit;
- [ ] install only declared dependencies;
- [ ] download the pinned HF revision;
- [ ] verify every SHA256 before reconstruction;
- [ ] reconstruct/load without access to the original BF16 checkpoint except as
      explicitly allowed by the submitted code path;
- [ ] confirm tied embedding/head and tokenizer IDs;
- [ ] generate one fixed public smoke prompt;
- [ ] run the official/starter evaluator command if supplied;
- [ ] measure the exact size object named by the form;
- [ ] archive stdout, environment snapshot, and wall-clock/VRAM peak;
- [ ] verify repository permissions from a logged-out or grader-equivalent view.

The smoke prompt checks plumbing only and is never included in reported accuracy.

---

## 8. Submission form record

Paste the exact form labels and submitted values here before pressing submit.

| form field | submitted value |
|---|---|
| email/team identity | pending |
| track | Track 1 |
| compression band | C / 20–40% |
| GitHub link | pending |
| GitHub branch/tag | pending |
| Hugging Face link | pending |
| declared model size | pending |
| method summary | pending; factual compression recipe only |
| generation settings | pending / evaluator-controlled |
| submission timestamp | pending |
| confirmation receipt | pending |

Never store access tokens, passwords, or private form credentials in this file.

---

## 9. Official evaluation and postmortem

Complete after results are released without rewriting the pre-submission record.

| field | result |
|---|---|
| accepted/rejected | pending |
| measured size/band | pending |
| official accuracy/score | pending |
| leaderboard position | pending |
| evaluator settings learned | pending |
| discrepancy versus local | pending |
| next-week decision | pending |

### Corrections appendix

None.
