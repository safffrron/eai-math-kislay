# Weekly checkpoint 1 — Track-1 submission record

**Status:** submitted at 20% and 40% to Tracks 1 and 2; official evaluation pending

**Week:** 1

**Tracks:** 1 and 2

**Submitted targets:** B / 20% and C / 40%

**Working submission:** `short_c_block64_activation`

**Decision commit:** `c16ef5088336541c2a4ca7889e1936081cfab4ed`

**Submission deadline:** Friday, 2026-08-14 at 11:59 PM; timezone is not stated
in the supplied guidelines and must be confirmed.

This is the operational record for the weekly submission. It is distinct from
`../checkpoints/CHECKPOINT-5.md`, which freezes research conclusions. After submission this
file becomes immutable except for a clearly dated correction appendix and the
official evaluation result.

---

## 1. Evaluation tiers

| tier | contents | n | role |
|---|---|---:|---|
| **gate** | hard MATH-500 subset | 100 | fast experiment promotion |
| **checkpoint** | MATH-500 + AIME25 + HMMT Feb25 | 560 | weekly candidate ranking and selection |
| **holdout** | AIME26 + HMMT Feb26 | 63 | sealed final audit |

The gate is contained in the checkpoint data. Existing round evidence preserves
both the original gate and checkpoint generation files; the weekly collector
hashes both and uses checkpoint rows for paired comparisons. Future weeks should
derive the gate slice from checkpoint rows to avoid redundant generation.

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

The recorded weekly evidence used repetition penalty 1.20 and max new tokens
32,768. The submitted evaluation script defaults to 65,536 tokens as a
truncation-rescue setting; these values are kept separate so the historical
32K measurements are not mislabeled. Record exact raw-generation paths and
hashes in the manifest below.

### Gate — n=100

| candidate | accuracy | parse | truncation | mean tokens | acc \| finished | raw SHA256 |
|---|---:|---:|---:|---:|---:|---|
| block64 | .940 | see evidence | see evidence | see evidence | see evidence | evidence manifest |
| block16 | .940 | see evidence | see evidence | see evidence | see evidence | evidence manifest |
| per-tensor activation | .970 | see evidence | see evidence | see evidence | see evidence | evidence manifest |
| block4 | .930 | see evidence | see evidence | see evidence | see evidence | evidence manifest |
| fixed `m5l6a8e4` | .940 | see evidence | see evidence | see evidence | see evidence | evidence manifest |

### Checkpoint — n=560

| candidate | accuracy | parse | truncation | mean tokens | acc \| finished | paired flips vs selected | raw SHA256 |
|---|---:|---:|---:|---:|---:|---|---|
| block64 | .929 | .961 | .046 | 7,622 | .972 | reference | evidence manifest |
| block16 | .925 | .961 | .046 | 7,551 | .968 | 19 selected-only / 17 candidate-only; p=.8679 | evidence manifest |
| per-tensor activation | .923 | .961 | .041 | 7,817 | .961 | 19 / 16; p=.7359 | evidence manifest |
| block4 | .921 | .954 | .048 | 7,363 | .968 | 20 / 16; p=.6177 | evidence manifest |
| fixed `m5l6a8e4` | .916 | .950 | .052 | 7,805 | .966 | 26 / 19; p=.3713 | evidence manifest |

Report per-dataset accuracy for MATH-500, AIME25, and HMMT Feb25 in addition to
the aggregate. For differences under two points, preserve paired correct/incorrect
flips and McNemar output; an aggregate rank alone is not a mechanism claim.

### Holdout — n=63

**Precommitted artifact:** `short_c_block64_activation`

**Selection commit SHA:** `c16ef5088336541c2a4ca7889e1936081cfab4ed`

| candidate | eligibility | accuracy | parse | truncation | mean tokens | acc \| finished | raw SHA256 |
|---|---|---:|---:|---:|---:|---:|---|
| physical block64 | selected final audit | **.540** | .683 | .317 | 21,305 | .791 | evidence manifest |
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
| chosen candidate | physical `short_c_block64_activation` artifact |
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
| measured artifact file | 3,350,387,629 bytes |
| declared form size | 3,350,387,629 bytes on disk; 3,349,966,080 tensor payload |
| max new tokens | submitted default 65,536; recorded evidence used 32,768; evaluator control pending |
| repetition penalty | working value 1.20; evaluator control pending |
| tokenizer revision/hash | pending |
| compression artifact SHA256 | `662c5d2d170b18e23297b27fc0099831f1dcce1c836109d0e5d45dd85ff37d09` |
| decompressor/code SHA256 | pending |
| restored state hash or tensor digest | pending |
| dependency lock/hash | pending |
| clean-load smoke result | restored artifact completed gate, checkpoint, and holdout |

### Physical-artifact blocker

Round 14 constructed an ordinary expanded BF16 Hugging Face checkpoint for
quality evaluation and recorded an exact analytical packed representation. It
did **not** yet write the block-adaptive codes/scales/selectors as the Hugging
Face submission checkpoint. Therefore 3,349,966,080 bytes is a charged design
size, not yet a measured submitted file or compressed tensor payload.

Before this weekly checkpoint can close:

1. pack each row block at its selected width with the exact RTN grid used during
   Round 14;
2. store scales, width selectors, tensor shapes, aliases, protected BF16 tensors,
   tokenizer/config metadata, and no excluded vision/MTP weights unless required;
3. restore those streams into the identical BF16 text-model tensors;
4. prove tensor equality against the Round-14 expanded checkpoint or report the
   exact maximum error expected from BF16 serialization;
5. run the supplied `reference/evaluation/eval_submission.py` end to end;
6. record both sizes it prints: on-disk checkpoint bytes and compressed
   `state_dict` tensor bytes.

The supplied evaluator reports both quantities but the written guidelines do
not identify which one defines the 10/20/40 target. Ask the TA before relying on
the 33,920-byte analytical margin.

### Implemented physical proof

The local implementation is complete; this subsection remains pending only
until its Pandu output is pasted back:

- `eaimath-block-adaptive-c-v1` stores a flat tensor payload so the starter's
  immediate `state_dict` audit counts every packed byte;
- selected row blocks are grouped by width and stored as dense integer codes,
  FP16 group scales, and one uint8 selector per block;
- tied aliases are recorded without charging their storage twice;
- unallocated text tensors, extra allocation rows, selector-byte mismatches,
  and tensor-byte mismatches are hard failures;
- omitted vision/MTP tensors are restored as zeros solely to satisfy the
  multimodal wrapper expected by vLLM;
- the packer quantizes the unquantized short2500 source once and compares its
  restoration to the evaluated Round-14 expanded fake-quant checkpoint;
- both physical tensor bytes and the actual `.pt` file must remain below
  3,360,000,000 bytes.

The finalization runner evaluates the restored artifact on gate and checkpoint
before opening holdout. It aborts if checkpoint accuracy is below .91. Paired
flips versus the expanded checkpoint are recorded when the older raw generations
are present, but their absence is not treated as model failure: the new physical
n=560 run is the authoritative submission measurement. Only after that check
does it run the one precommitted holdout.

The first Pandu attempt completed packing, restoration, gate, and checkpoint:

| physical result | value |
|---|---:|
| tensor payload | 3,349,966,080 B |
| actual `.pt` file | 3,350,387,629 B |
| SHA256 | `662c5d2d170b18e23297b27fc0099831f1dcce1c836109d0e5d45dd85ff37d09` |
| gate | .980 / n=100 |
| checkpoint | **.914 / n=560** |
| parse / truncation | .945 / .055 |

It stopped before holdout solely because the old Round-14 raw generation file
was no longer on Pandu. Commit after this note removes that obsolete dependency;
rerunning resumes at holdout without repeating the completed evaluations.

The resumed run completed. Holdout was 34/63=.540 overall: AIME26 20/30=.667
and HMMT Feb26 14/33=.424. Twenty generations truncated and none of those were
correct; 34/43 finished generations were correct (.791). This is a sealed audit,
not a reason to change the precommitted model.

Run on Pandu from a clean, updated checkout:

```bash
cd ~/projects/eai-math-kislay
git pull
conda activate eai
unset CUDA_VISIBLE_DEVICES
./scripts/run_weekly_checkpoint1.sh 2,3 data/traces.jsonl
```

Paste the complete output of:

```bash
python scripts/39_collect_weekly_checkpoint1.py
sha256sum checkpoints/week01_track1_40_block64.pt
```

---

## 6. Submission repositories and immutable links

The dedicated GitHub repository must be named/structured as `CS6013`. Keep it
private or otherwise inaccessible to every other student, and add only the TAs
and instructor as collaborators. Use an immutable tag as an internal audit aid,
but submit the prescribed `main` branch URL. Pin the Hugging Face model to a
commit hash in this record even though the form URL may name the repository.

| item | link/revision |
|---|---|
| research repository commit | `797afa7` for physical finalization; later documentation commit pending |
| submission GitHub repository | `https://github.com/safffrron/CS6013/tree/main/25M2111/Week01/Track1_40/Submission01` |
| required submission path | `25M2111/Week01/Track1_40/Submission01` |
| submission branch | `main` (prescribed URL) |
| submission Git commit | `54ab701d8598616db476bbc602bf642d29b631df` |
| immutable Git tag/release | pending; recommended `week-01-track1-40-final` |
| Hugging Face repository | `https://huggingface.co/safffrron/25M2111-Week01-Track1-40-Submission01` (upload pending) |
| Hugging Face commit/revision | pending |
| form response/archive | pending |

Required URL templates:

```text
https://github.com/<github-username>/CS6013/tree/main/<ENROLLMENT_NO>/Week01/Track1_40/Submission01
https://huggingface.co/<huggingface-username>/<ENROLLMENT_NO>-Week01-Track1-40-Submission01
```

The second repository must contain the exact compressed checkpoint for this
weekly submission. Its visibility/collaborator mechanism must also satisfy the
no-student-sharing rule.

### Required submission folder

```text
CS6013/
└── <ENROLLMENT_NO>/
    └── Week01/
        └── Track1_40/
            └── Submission01/
                ├── code.py
                ├── convert_from_hf_checkpoint.py
                ├── dequantize_to_bf16.py
                ├── pyproject.toml
                ├── README.md
                ├── configs/
                ├── evaluation/
                └── results/
```

The written guidelines explicitly request conversion and BF16-dequantization
implementations. The supplied starter evaluator specifically imports `code.py`
and requires callables named `convert_from_hf_checkpoint` and
`convert_to_hf_checkpoint`. Provide both the compatible `code.py` API and the
two clearly named wrapper scripts rather than betting on one interpretation.

The folder must also include model/runtime configuration, `pyproject.toml`,
training and inference pipelines, evaluation scripts, experiment configs,
quantitative results, and relevant technical documentation.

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
- [ ] add every required TA/instructor collaborator and no student collaborator;
- [ ] verify the GitHub URL exactly matches the prescribed enrollment/week/track/target path;
- [ ] verify the Hugging Face repository name exactly matches the prescribed template.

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

The form permits at most one submission for each of Track 1 and Track 2 during
the week. If multiple Track-1 forms are sent, only the last is evaluated. After
submitting, freeze the submission folder/revision as instructed.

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

#### August 14 submission clarification

The TA subsequently clarified that students may submit at any or all of the
10%, 20%, and 40% targets. One Google Form response may contain at most one
Track 1 and one Track 2 model at the same target. A Track 1 model may be reused
for Track 2 when its compression technique can be leveraged for CUDA inference;
the CUDA implementation itself is not required. This supersedes the earlier
one-chosen-band interpretation without rewriting the pre-clarification record.

Week 1 therefore prepared two form responses:

| target | Track 1 | Track 2 | physical evidence |
|---:|---|---|---|
| 20% | `Track1_20/Submission01` | identical artifact at `Track2_20/Submission01` | 1,626,481,790 B; .879 n=560 |
| 40% | `Track1_40/Submission01` | identical artifact at `Track2_40/Submission01` | 3,350,387,629 B; .914 physical n=560 |

The 20% CUDA argument is direct W3/W4/W8 weight-only execution plus a compact
30k-row output projection. The 40% argument groups block64 rows by their
selected W4/W5/W6/W8 widths and dispatches packed WnA16 kernels, with 12/16-bit
blocks falling back to BF16. Zlib is explicitly treated as storage transport,
not as an inference acceleration method.

#### August 14 submission closure

The user confirmed that both target forms were submitted, each containing the
same-target Track 1 and Track 2 entries. Exact confirmation receipt identifiers
and timestamps were not pasted into the research repository.

| target/track | GitHub | Hugging Face | artifact bytes | SHA256 |
|---|---|---|---:|---|
| 20% / T1 | [GitHub](https://github.com/safffrron/CS6013/tree/main/25M2111/Week01/Track1_20/Submission01) | [Hugging Face](https://huggingface.co/safffrron/25M2111-Week01-Track1-20-Submission01) | 1,626,481,790 | `2b63ba3af765f54baf78536c0b46b4a8ccf9f6ac2b294001b7653e9069410091` |
| 20% / T2 | [GitHub](https://github.com/safffrron/CS6013/tree/main/25M2111/Week01/Track2_20/Submission01) | [Hugging Face](https://huggingface.co/safffrron/25M2111-Week01-Track2-20-Submission01) | 1,626,481,790 | same bytes as T1 |
| 40% / T1 | [GitHub](https://github.com/safffrron/CS6013/tree/main/25M2111/Week01/Track1_40/Submission01) | [Hugging Face](https://huggingface.co/safffrron/25M2111-Week01-Track1-40-Submission01) | 3,350,387,629 | `662c5d2d170b18e23297b27fc0099831f1dcce1c836109d0e5d45dd85ff37d09` |
| 40% / T2 | [GitHub](https://github.com/safffrron/CS6013/tree/main/25M2111/Week01/Track2_40/Submission01) | [Hugging Face](https://huggingface.co/safffrron/25M2111-Week01-Track2-40-Submission01) | 3,350,387,629 | same bytes as T1 |

The C40 clean-room audit cloned the public GitHub repository, downloaded and
hash-checked the public Hub artifact, imported the mandatory root-level
`code.py`, restored the BF16 model, refused an accidental overwrite on a second
restore, and completed a fixed smoke generation. The B20 path shares the same
tested runtime design but was not independently restored end-to-end before the
form submission; retain that distinction until official evaluation arrives.
