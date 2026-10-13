# Week08 / midterm release record — updated 13 October 2026

Status: the owner reports the entire A/B preparation/upload/official-verification
block completed successfully. Exact receipts/scores have not been pasted;
do not invent their sample accuracies. **C repackage/upload/verification passed**
in the supplied 5 October log. The owner now reports midterm evaluation is over;
no new leaderboard scores or form receipts were supplied. Previous weekly submissions
are frozen. The owner authorized new Midsem releases for all three targets.
Initial Week08 code was published in `safffrron/CS6013` at commit `5d5d89c`.
The owner now selects exact Week2 C instead of a new C experiment. Only the
then-unverified Week08/Compression_40 code was updated; A/B code stayed frozen.
All published release code and checkpoints are now treated as frozen.
C-only release commit: `173426b`.
Old Week01/Week02/Week05 subtrees are unchanged. The unsubmitted local Midsem
draft was not pushed. The internal LaTeX reference is not in the submission repo.

## Contract and selected models

Read the [updated instructions](https://apd10.github.io/CS6013_Fall26/course_lectures/project/updated_instructions.pdf).
The latest October5 15:53 TA reply supersedes the October3 naming advice:
**verify with week8 and submit the same Week08 URLs**. No Midsem name adapter
is needed. BF16 reconstruction follows the supplied newer TA clarification and
the actual evaluator, despite FP16 text still in the downloaded PDF.
Self-contained HF containers require no reference weights, Internet, credentials
or calibration during decompression. GitHub retains compression/decompression
entrypoints, dependencies and explicit reproduction inputs; HF contains only
the model file and managed .gitattributes. No report is uploaded by these tools.

| Target | Selection | Local R43 main | Complete model bytes | Status |
|---|---|---:|---:|---|
|10%|R41 hidden8, R43 `a_hidden`|230/560 (41.07%)|847,700,737|owner reports upload/eval success|
|20%|R42 tile-weight, R43 `b_tile`|515/560 (91.96%)|1,715,523,380|owner reports upload/eval success|
|40%|Exact Week2 R18 nested-tail|R23 historical91.8%|3,171,971,637|pasted official receipt: PASS, exit0|

The complete-file conservative ceilings are864,000,000 /1,728,000,000 /
3,456,000,000B. The course's actual size_frac determines classification;
the verifier rejects any overshoot, not just rounded display percentages.
A main alone does not prove superiority to CE; its stronger R43 GSM transfer
supports selection. B tile wins main but not every panel. C now reuses the
Week2 R18 model: R23 main91.8%, holdout60.3%; R27 reset91.6%. It is a known
submission, not an established universally best C. The old 94.6% maximum is
not a current-policy promise. Repack changes the file format, not the decoded
BF16 text weights. No new training, calibration or bake-off is requested.

## Historical verification commands — do not rerun for housekeeping

Use one free physical GPU for each evaluator. These commands do not mutate eai.
The official evaluator builds a separate disposable uv environment, as before.
The following A/B block has already succeeded per the owner; **do not rerun it**
just because C changed. It is retained here as an operational record.

```bash
cd ~/projects/eai-math-kislay
conda activate eai
git pull
unset CUDA_VISIBLE_DEVICES
python scripts/219_prepare_midsem.py 10
python scripts/219_prepare_midsem.py 20
python scripts/221_upload_midsem.py 10
python scripts/221_upload_midsem.py 20
python scripts/222_verify_midsem_eval.py 10 3
python scripts/222_verify_midsem_eval.py 20 3
```

The GitHub token prompt belongs to the course **downloader** for the private
code repository, not our offline decoder. Never paste credentials in chat.
TAs use their own authorized repository access. Their offline compute node
needs downloaded code, the self-contained HF checkpoint, evaluation data and
preinstalled dependencies (or an offline package cache). Our decoder and model
inference make no base-model download. The overall wrapper does fetch code/HF
files and install dependencies; its successful run was not a network-isolated test.

C's following CPU-repack/upload/verification block also completed. Retained
for reproducibility, not a request to modify or rerun the frozen release:

```bash
git pull
python scripts/219_prepare_midsem.py 40
python scripts/221_upload_midsem.py 40
python scripts/222_verify_midsem_eval.py 40 3
```

The original3,359,426,040-byte artifact must match SHA256
`fce48abc65e13f86308f6886417c640fb72ea6b48389818b75574221f5717dd0`.
The repack checks every decoded BF16 text tensor against the original decoder
before publication. Tokenizer/config assets come from the retained R14 source,
not downloaded base weights. The original Week2 artifact/upload is untouched.
The abandoned C comparison helper (223) was removed during post-midterm cleanup;
no completed comparison or measured result was deleted.

Preserve `experiments/midsem/runtime/official-10.json`, `official-20.json` and
`official-40.json` on Pandu. A/B exact receipts remain useful to archive; their
sample accuracies have not been independently read here. Do not mark a form verified on upload success
alone. Fresh verification can consume substantial scratch disk; no blanket
cleanup is bundled. Full training reproduction is provided but has not been
rerun locally; it needs documented original calibration inputs, separate from
evaluation. All model weights are on Pandu, not this development checkout.

## Official Week08 verification

The current public-release evaluator commit is
`31e1a8dc7da23ca8d0ce7b6b8f008bb6a5dbaa64`. Script222 invokes its **unchanged**
eval.sh with `--week 8` and matching Week08 GitHub/HF URLs. The earlier proposed
Midsem adapter was removed before publication following the TA's explicit
approval of Week08. No grading or name-validation patch is used.

Each verification records the script hash, unchanged-script check and the
established cu129 wheel source selection (avoids the PyPI CUDA13 runtime
mismatch). Prompts, scoring, model loading and size calculation are not
patched. A successful receipt is `PASS_OFFICIAL_RUNTIME`, with `verified`
and `unmodified_official_eval_pass` true. A/B success is owner-reported. C's
pasted receipt has both flags true, exit0, status `PASS_OFFICIAL_RUNTIME`,
size_frac0.366574, and1/2 sample accuracy (parse2/2). This is runtime integration
evidence, not a hidden-test accuracy estimate or packed-GPU-memory benchmark.

C upload revision: `9c335e234d27ce1887f4b4ad7fe32c51c68081f1`.
C package SHA256: `b87eb09f25996dd69b455ab52a00a6a494aed03d75e7905106366cacff922c68`.
All three public HF model hashes/sizes and private GitHub folders were checked
on5 October. GitHub collaborator access was configured for apd10, HasmitaKurre
and lavinianongbri. This is a dated access check, not a permanent-access guarantee.

Local checks:78 codec/export/evaluator/round-regression tests pass. The official
Week08 naming validator is also tested directly for all targets and rejected
mismatches. These do not establish full-model CUDA compatibility or a hidden
test score; use the Pandu receipts for official runtime certification.

## Published Week08 URLs (checked 5 October)

|Target|GitHub|Hugging Face|
|---|---|---|
|10|[Code](https://github.com/safffrron/CS6013/tree/main/25M2111/Week08/Compression_10/Submission01)|[Model](https://huggingface.co/safffrron/25M2111-Week08-Compression10-Submission01)|
|20|[Code](https://github.com/safffrron/CS6013/tree/main/25M2111/Week08/Compression_20/Submission01)|[Model](https://huggingface.co/safffrron/25M2111-Week08-Compression20-Submission01)|
|40|[Code](https://github.com/safffrron/CS6013/tree/main/25M2111/Week08/Compression_40/Submission01)|[Model](https://huggingface.co/safffrron/25M2111-Week08-Compression40-Submission01)|

Track2 relevance is prospective packed weight/codebook computation, not the
BF16 restoration benchmark. No custom CUDA kernel or measured speedup is
claimed. The course report has a strict no-AI policy; the separately requested
AI-generated technical reference is internal learning material, not a course
report, and paraphrasing it does not automatically satisfy that rule.
