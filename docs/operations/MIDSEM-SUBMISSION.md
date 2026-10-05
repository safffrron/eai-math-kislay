# Midsem release preparation — 5 October 2026

Status: code prepared; **Pandu build/comparison, HF uploads and actual evaluator
runs are pending**. No form has been submitted. Previous weekly submissions
are frozen. The owner authorized new Midsem releases for all three targets.
Week08 code is published in `safffrron/CS6013` at commit `5d5d89c`.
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
|10%|R41 hidden8, R43 `a_hidden`|230/560 (41.07%)|847,700,737|exact retained package; verify next|
|20%|R42 tile-weight, R43 `b_tile`|515/560 (91.96%)|1,715,523,380|exact retained package; verify next|
|40%|R16 seed1501/raw-scale rebuild|not yet measured|not yet measured|distinct from old submissions; build/compare first|

The complete-file conservative ceilings are864,000,000 /1,728,000,000 /
3,456,000,000B. The course's actual size_frac determines classification;
the verifier rejects any overshoot, not just rounded display percentages.
A main alone does not prove superiority to CE; its stronger R43 GSM transfer
supports selection. B tile wins main but not every panel. C historical R16
93.2% became91.8% in R23; Week2 R18 tied that main and won holdout60.3% vs52.4%.
No claim that the newly rebuilt C is already better. See the shortlist and
R43 analysis for population and sampling caveats.

## Normal Pandu commands

Use one free physical GPU for each evaluator. These commands do not mutate eai.
The official evaluator builds a separate disposable uv environment, as before.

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
needs only downloaded code and the self-contained HF checkpoint.

Build and compare the distinct C on a free GPU (replace3 as needed):

```bash
python scripts/219_prepare_midsem.py 40 --gpu 3
python scripts/223_compare_midsem_c.py 3
```

The comparison is two sequential560-question evaluations under the same
full-vocabulary TA-style local policy. It is not official certification.
Send `experiments/midsem/runtime/c-comparison/comparison.json` before deciding
whether to submit it. After selecting C:

```bash
python scripts/221_upload_midsem.py 40
python scripts/222_verify_midsem_eval.py 40 3
```

Send `experiments/midsem/runtime/official-10.json`, `official-20.json` and
eventually `official-40.json`. Do not mark a form verified on upload success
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
and `unmodified_official_eval_pass` true. No such receipt exists yet.

Local checks:76 codec/export/evaluator/round-regression tests pass. The official
Week08 naming validator is also tested directly for all targets and rejected
mismatches. These do not establish full-model CUDA compatibility or a hidden
test score; Pandu verification remains required.

## URLs (prepared code paths; HF becomes live only after upload)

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
