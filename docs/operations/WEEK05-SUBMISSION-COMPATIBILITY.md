# Week 5 submission compatibility audit

Updated2026-09-17. **Both models were submitted and graded:** Genya Track1
10%=0,20%=6.4 in the public Week5 records checked16 September. Track2 scores
and remarks are blank; A's zero cause remains unresolved. Local official
eval.sh checks PASSED, but their2/2 sample is not hidden-test evidence.
[Public grading source](https://apd10.github.io/CS6013_Fall26/leaderboard/assets/cs6013ProjectGrading%20-%20Week5%28Anon%29.csv).
Week 1/2 remain frozen. This is an operational code/packaging
record, not the course's midterm/endterm project report.

## Final official verification: passed on Pandu

The owner's two supplied terminal logs and final receipts report:

| Target / candidate | Official size_frac | Official sample | Status / exit | Verified |
|---|---:|---:|---|---|
| 10% / R39 A long-KD |0.097924 (9.7924%)|2/2 correct, 2/2 parsed|ok / 0|true|
| 20% / B protect-down |0.197568 (19.7568%)|2/2 correct, 2/2 parsed|ok / 0|true|

These are integration checks on **two actual public sample questions**, not 30
observations, a new research benchmark, or the hidden leaderboard. The launcher's
LIMIT=30 is a cap; the provided public dataset yielded only two questions.
Both runs completed model restoration, vLLM serving, generation, grading and
scoped cleanup with no evaluation error. Missing Slack configuration is harmless.

Evidence provenance: user attachments `2cc421dd-5cd5-4075-84f8-376ecddf40ac`
and `d4e65765-eaa4-4f16-b89a-2f5408902711`; the latter also includes both final
receipts. Successful workspaces are `compression10-lmg8pi8r` and
`compression20-7gda8o08` under `.work/week05-official/`. Physical GPU1;
32,000 max output tokens; memory utilization0.90; max32 sequences.
Evaluator commit `31e1a8dc7da23ca8d0ce7b6b8f008bb6a5dbaa64`;
unchanged eval.sh SHA256
`fa0f3f9ba3aa1b80de7ff90635b72ccb62582828225d1a16e4226e679c74a875`.
The explicit local dependency-source change selects official vLLM0.22.0+cu129
instead of the incompatible default PyPI binary; it does not modify evaluation
logic or submitted models. The receipts record this qualification.

Final submission URLs (tested code and checkpoints remain unchanged):

- 10% [GitHub](https://github.com/safffrron/CS6013/tree/main/25M2111/Week05/Compression_10/Submission01)
  and [Hugging Face](https://huggingface.co/safffrron/25M2111-Week05-Compression10-Submission01),
  HF revision `7823479e22ab70acc23641e42945ac1a68442c4d`.
- 20% [GitHub](https://github.com/safffrron/CS6013/tree/main/25M2111/Week05/Compression_20/Submission01)
  and [Hugging Face](https://huggingface.co/safffrron/25M2111-Week05-Compression20-Submission01),
  HF revision `ae12a46a9472bd7a582287135de02388f5ad6656`.

Before form submission the owner confirmed no Week05 form had yet been sent
and authorized correcting stale public README status. CS6013 commit `205ffa5`
updates only the root README, both Week05 submission READMEs and their two
source-manifest README hashes/status fields. All 27/37 listed file hashes were
checked respectively; executable files and Week01/02 trees are unchanged from
the evaluated code. Source README templates in the research repository match.
HF remains the exact verified payload with no added model card or code files.

The owner subsequently authorized the Track2 explanation before form submission.
CS6013 commit `9df1c7f` adds it to both Week05 READMEs and the root overview,
with matching README manifest hashes. The explanation proposes fused per-tile
codebook lookup/dequantization and matrix multiplication on packed weights. It
explicitly distinguishes potential weight-memory savings from the current full
BF16 serving path, does not assume native three-bit arithmetic, and does not
claim lossless archive coding alone provides acceleration. No speedup or target
percentage of device memory has been measured. Code, dependencies, checkpoints
and earlier-week files remain unchanged. The same URLs can be nominated for
Track2 under the supplied course clarification; form submission is still not
confirmed. The maintained shortlist now separates strict Week5 eligibility from
historical A/B research-budget rankings and marks both selected entries ready.

The owner can now mark the local eval.sh verification field Yes and submit the
corresponding Week05 entries. No Google Form submission has been performed or
confirmed here. Freeze the tested submission folders and HF payloads; no reupload
or additional model changes are needed. Research reserves remain unsubmitted.

Credentials: the hidden token prompt is in research-only launcher192, not in
either submitted decompressor. The TA's official eval.sh expects their own
GITHUB_USERNAME/GITHUB_TOKEN in its environment for repository access; it fails
early if absent rather than asking through our decoder. Neither student token
nor interactive login is needed to reconstruct a locally downloaded checkpoint.

## First official runs: CUDA binary mismatch, not an accuracy result

The owner's logs confirm HF20% upload revision
`ae12a46a9472bd7a582287135de02388f5ad6656` with the expected
1,709,568,267 bytes and SHA256
`c188ad0e9ab98647539ad2dfdea28dacf3830d3e2cfbfd4aab379ab8317d3fce`.
Both official runs passed naming/layout/download, measured size_frac0.097924
and0.197568 respectively, and reconstructed723 tensors into9 BF16 shards with
the expected hashes, tied head and zero visual state. Neither reached question
evaluation. Both receipts correctly said `verified: false`.

The full server traceback ends at `vllm/platforms/cuda.py: import vllm._C`,
raising `ImportError: libcudart.so.13 ... No such file or directory`. The
course dependency file pins torch to its cu129 index but leaves vLLM0.22.0 on
PyPI; the installed extension requires CUDA13. This is not the submitted
decoder (which already succeeded), not GPU contention, and not a model-quality
result. A similar upstream report is
[vLLM issue44335](https://github.com/vllm-project/vllm/issues/44335).

The launcher now adds exactly one local dependency-source entry to the cloned
course `pyproject.toml`, under `[tool.uv.sources]`: official **vLLM0.22.0+cu129**
for Linux x86_64. The URL was read from the
[official release index](https://wheels.vllm.ai/0.22.0/cu129/vllm/) and checked
available (HTTP200;472,995,605 bytes):
`https://wheels.vllm.ai/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/vllm-0.22.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl`.
This matches the TA's stated vLLM0.22.0+cu129 setup. We do **not** install
CUDA13 globally, symlink different CUDA major-version libraries, edit eval.sh,
change its model/prompt/grader, or change any submission/HF weights.

The dependency-source override is explicit in `dependency-source-change.json`
and the final receipt, including original/patched pyproject hashes and the
unchanged eval.sh hash. Before any model download/restoration, the launcher now
runs the course `uv sync --extra cuda129`, imports `vllm._C` and the complete
API-server module, checks torch CUDA12.9/vLLM0.22.0+cu129 and performs a one-element
GPU operation. Failure stops before redoing model work. The corrected full
official sample runs have now passed as recorded above. The official script's
subsequent uv sync preserves the explicit source.
The correction touches only the isolated local course environment, not eai,
CS6013 submission files, or already uploaded checkpoints. No reupload is needed.

Resume with `git pull --ff-only`, then the same commands:
`python scripts/192_verify_week5_eval.py 10 1` and
`python scripts/192_verify_week5_eval.py 20 1`, using GPU1 only if free.
These are fresh official attempts, not changes to R40. uv reuses downloaded
package caches. Do not mark the form verified until the corrected run succeeds.

Token clarification: the hidden prompt belongs only to research-side launcher192.
Neither submitted decompressor contains an input/token prompt. The official
evaluator requires the operator's own GitHub username/token for repository
download; on the TA side those are their credentials configured once in the
environment. Our decoder needs only the locally downloaded checkpoint path,
never the student's token or internet access.

## Budget extension completed; strict classification and official verification

The two user-supplied logs show a clean Ctrl-C during spread-depth main, followed
by a successful resume on GPUs2,3. Final status is
`LOCAL_SCREEN_COMPLETE_NOT_SUBMITTED`. No remaining budget stage needs rerunning.
Completed build/evaluation outputs were reused. The restart changed GPU IDs,
not the intended model/prompt/sampling contract; this does not prove bitwise
invariance across GPU scheduling. Raw supplied summary is retained in
[week05-budget-evidence.json](week05-budget-evidence.json), outside runtime paths
to avoid another untracked-file `git pull` collision on Pandu.

| Candidate | Gate /100 | Dev /100 | Main /560 | Main truncations | size_frac |
|---|---:|---:|---:|---:|---:|
| Matched Week2 control |90|37|507|21|not a new submission |
| min_change |92|36|not promoted|—|0.1975352884 |
| protect_down |95|36|507|4|0.1975684389 |
| spread_depth |94|39|501|4|0.1975609498 |

All three new hybrid containers pass both actual physical accounting and the
TA tensor-byte calculation. Protect-down:1,709,568,267 physical bytes,
1,709,510,011 counted tensor bytes,18,431,733 physical-byte margin below our
conservative1,728,000,000 ceiling. SHA256:
`c188ad0e9ab98647539ad2dfdea28dacf3830d3e2cfbfd4aab379ab8317d3fce`.

Interpretation: keeping down projections at4-bit is a useful compliant trial,
not a newly established accuracy frontier. It gains5 gate answers, loses1 dev
answer and ties main exactly. The main truncation drop21→4 (81% fewer) has
**not** become additional correct answers overall. This reinforces the need
to inspect wrong completed solutions, not optimize termination alone.
Spread-depth's dev+2 did not transfer (main−6); min_change has no main result
by the predeclared two-nominee funnel, not because it crashed. Paired flips,
confidence intervals and detailed failure categories cannot be recovered from
these aggregate counts. Main includes previously exposed questions and is not
a fresh confirmatory holdout. Never pool gate/main as independent observations.
All scores here use the existing eai/vLLM0.19.1 screen, not TA0.22.

The owner explicitly authorized submitting protect-down despite its tie, as a
new Week5 experimental20% entry. No x_gdn/R34 reserve is released. The unchanged
Week2 control is comparison-only. New code template:
`submissions/week05_compression20/`; exporter189 accepts `--target 20`, and
uploader190 accepts `--target 20` with the exact selected hash and file size.
The package includes portable compression stages plus an explicit packaging-only
mode; full4B retraining through the exported wrapper has not been rerun.
Published the new20% code folder at CS6013 commit `7cdbb4e`; HF20% upload and
both official GPU verifications subsequently succeeded as recorded above.
Week01/02 and Week05/Compression_10 trees are unchanged (combined tree-list
SHA256 `88d31483621023e5b4ea864337c9b917cd55d1d955aa7b82168ec7754c7abf07`).
Local checks:23 targeted unit/package tests passed; the exported B decoder also
passed a tiny native-Qwen GPTQ/quantized-embedding reconstruction with sockets
and reference-weight loading denied, exact state tensors and exact logits.
This is not a full-size vLLM0.22 capacity or accuracy test.

New TA communications, supplied by the owner:

- **size_frac determines the bucket; even0.2001 is40%, not20%.** We retain
  conservative physical ceilings as additional guardrails, never round down or
  count only a favorable subset of required tensors.
- **The unmodified official eval.sh must pass locally before the Week5 form's
  verification flag can be checked.** Uploads, offline reconstruction and our
  local screening suite are not substitutes. If a form was already submitted,
  first verify and then the owner resubmits with the flag.

### Run the official evaluator on Pandu

[`public-release/eval.sh`](https://github.com/apd10/CS6013Fall_ProjectEval/blob/public-release/eval.sh)
was rechecked at commit `31e1a8dc7da23ca8d0ce7b6b8f008bb6a5dbaa64`.
`192_verify_week5_eval.py` clones that unmodified release, creates one input row
with the exact published Week05 URLs and invokes **bash eval.sh ... --week 5**.
It does not replace the evaluator, edit its prompt/grader or sign an honor pledge.
It uses a fresh workspace on each attempt, preventing stale success/restore
reuse. Logs stay under `.work/week05-official/compression<TARGET>-*/evaluator/`.

```bash
cd ~/projects/eai-math-kislay
conda activate eai
git pull --ff-only
unset CUDA_VISIBLE_DEVICES
# uv is the course-required installer. Install only uv if it is absent:
command -v uv >/dev/null || python -m pip install uv
python scripts/190_upload_week5_hf.py --target 20
# Choose ONE genuinely free physical GPU; replace 0 below if needed.
python scripts/192_verify_week5_eval.py 10 0
python scripts/192_verify_week5_eval.py 20 0
```

The launcher securely prompts for a GitHub read token if `GITHUB_TOKEN` is not
already set; it is never written to our receipt. The official clone may retain
an authenticated remote URL if interrupted, so keep its workdir/logs private
and redact credentials before sharing. No Slack webhook is used. Internet is
needed for initial source/checkpoint/dependency downloads; the model decoder
itself is independently offline-capable.

The official `uv sync` uses separate `.venv` directories, not the active research
eai environment: TA Python3.12/vLLM0.22/cu129 versus research vLLM0.19.1. No
package upgrades in eai, no R40 global lock, no change to ongoing GPU jobs.
Each test uses one selected GPU at90% memory, max32 simultaneous sequences,
up to30 public sample questions (two present in the verified runs), default
official sampling and32,000 output tokens.
These are explicit supported resource overrides to avoid the Qwen/Mamba cache
problem at the script's35% memory default. Host cu129 driver support remains a
Pandu runtime test, not something verified on this Mac. Allow several GB of
dependency downloads and roughly10GB temporary model storage per sequential test.

Receipts: `experiments/weekly/week05/runtime/official-10-receipt.json` and
`official-20-receipt.json`. Success requires official `status=ok`, nonzero
evaluated questions, correct URLs/roll and size_frac within the selected bucket,
plus exit0. **Both are now verified.** The public sample score measures local
integration, not the hidden leaderboard. By default the official batch script
stops its own server and removes its downloaded/reconstructed copies on success
or failure; research checkpoints and original HF uploads remain untouched.

## Pandu preparation outcome and budget extension (13 September)

User-provided preparation log verifies the following; these are packaging
outcomes, not new accuracy measurements:

| Candidate | Complete physical bytes | Conservative ceiling | Result |
|---|---:|---:|---|
| R39 A long-KD |847,371,973|864,000,000|Size pass; offline BF16 restore succeeds |
| B AutoRound-200 |1,852,802,645|1,728,000,000|Rejected;124,802,645 bytes over |

A's flat payload SHA256 is
`d47a75531e1bfac0482606e705a3e7366c1e3494fa76b25c0cfcd391843f4338`.
B's is `de1843d04c82c05402bf6fb28493aee14d45016417bb82a5ec57c7ba2ac81900`.
Both passed exact lossless container roundtrip; B deliberately was not restored.
A restored723 tensors in9 BF16 shards, tied head alias, zero visual state,
without reference model loading. At this preparation stage the TA runtime test
was pending; the later two-question official sample pass is recorded above.

Historical smaller B models exist: R13 and R18 were already submitted; R31's
apparent on-policy improvement did not survive deterministic R33 replay
(484/560 vs R13's493/560). R34 embed16/attention10 had gate-only evidence, not
a demonstrated improvement over Week2, and their new complete-container sizes
are unmeasured. Do not misstate all historical B models as oversized, or call
a new B contender eligible based on its old `.ptz` byte count alone.

The owner initially chose A-only unless a compliant B contender was established;
the completed-screen selection above supersedes that provisional direction.
The separate R40 budget extension does not change or restart its78-stage run:

- `186_build_week5_budget.py`: three AutoRound/retained-GPTQ hybrids. Change
  selected MLP matrices from4-bit to calibrated3-bit; protect GDN, attention,
  embeddings and predictor. Rank by decoded perturbation per entropy-coded byte,
  protect down-projection, or spread across depth. Deduplicate identical choices.
- Aim for1.710GB, leaving18MB for overhead; measure actual complete files with
  the same exact lossless codec. No silent GDN downgrade or forced size pass.
- `187_run_week5_budget.py 0,1`: runs independently on the explicitly selected
  free GPUs while R40 can continue on other GPUs. A budget-specific lock blocks
  duplicate budget runners only. Add `--wait-for-round40` to opt into queuing
  when reusing R40's GPUs. The script builds,
  restores eligible models and Week2 comparison, evaluates gate/dev, freezes
  two nominees and compares main560 with Week2. Full vocabulary, BF16,
  TA prompt and32000-token/T1/Qwen sampling knobs, seed42 per request.
- These are **local existing-eai screening scores**, not a claimed exact replay
  of the TA server, parser or verifier. Main overlaps exposed gate; no fresh
  holdout or automatic superiority claim. No reserve uploaded or altered.
- Re-running resumes completed builds/eval shards. Interrupted derived restores
  are renamed with `.interrupted-<timestamp>`, not erased. Allow roughly50GB of
  temporary restored models; originals and R40 training state remain untouched.

From a second terminal/tmux session (no Ctrl-C needed in the training terminal):

```bash
cd ~/projects/eai-math-kislay
git pull --ff-only
conda activate eai
unset CUDA_VISIBLE_DEVICES
python scripts/187_run_week5_budget.py 0,1
```

Return `experiments/weekly/week05/runtime/budget/final-evidence.json` afterwards.
Estimated local screening is several hours after starting, not
a measured runtime; hardware/generation lengths and eligible-arm count vary.

## Week05 10% code package and uploader

The code-only template is `submissions/week05_compression10/`.
`189_prepare_week5_submission.py` exports a self-contained `Submission01`
folder, including the required compression/decompression entrypoints, minimal
runtime dependencies and the actual R14/R38/R39 training implementations.
Frozen training data is a separate input to retraining; it is not needed by
decompression and must not be included in the public HF checkpoint.
`191_prepare_week5_calibration.py` gathers only the local training inputs and
already charged token/predictor side information, without uploading anything.

The exported package passed CLI/import tests and a tiny native Qwen test with
network access/reference-model loading denied during restoration: text weights,
zero visual weights and logits were exact. Its explicit packaging CLI also
round-tripped the learned representation in a fresh process. This is **not**
a rerun of portable full-model training, or TA vLLM0.22 serving certification.

The separate uploader `190_upload_week5_hf.py` verifies the selected A SHA and
size, uploads only `model.safetensors`, checks remote LFS SHA/size, and refuses
to overwrite a different remote model or remove unexpected repository files.
It never creates a README or exposes unselected B reserves. A successful upload writes a
receipt under the ignored weekly runtime directory; it does not submit a form.

Published the **code folder only** to CS6013 main at `6fd87d3` on13 September.
Week01/02 Git trees were verified unchanged (combined tree-list SHA256
`92b3e91d1addca486fa316df935be488b7377ad73ab904697782c23f38e25af2`).
Research implementation is `1625f1f`, with51 targeted tests passing.
The owner's subsequent upload log confirms the file was uploaded and its
remote hash/size verified at HF revision
`7823479e22ab70acc23641e42945ac1a68442c4d`,847,371,973 bytes, SHA256
`d47a75531e1bfac0482606e705a3e7366c1e3494fa76b25c0cfcd391843f4338`.
Form submission and TA-runtime serving validation remain unconfirmed.
The uploader is idempotent for this identical file; no re-upload is necessary.
Original upload command:

```bash
cd ~/projects/eai-math-kislay
conda activate eai
git pull --ff-only
hf auth whoami
python scripts/190_upload_week5_hf.py
```

Code: https://github.com/safffrron/CS6013/tree/main/25M2111/Week05/Compression_10/Submission01
HF uploaded checkpoint: https://huggingface.co/safffrron/25M2111-Week05-Compression10-Submission01

The user then interrupted the budget runner while it waited for R40's old
global lock; no budget stage had started and R40 was untouched. The default
global wait was unnecessarily restrictive for free GPUs0/1 and has been
replaced with the independent budget lock described above. CPU/RAM/disk are
still shared between concurrent suites; this does not claim hardware isolation.

## Owner decisions and current work

The user has authorized proceeding without TA replies: treat the new text-only
baseline as authoritative, use conservative ceilings, reconstruct BF16 and
allow one combined compression pipeline. The implementation uses864,000,000
bytes for10% and1,728,000,000 bytes for20%, charging the complete staged HF
file including runtime assets and decoding metadata.

- **10%: R39 long-KD**, strongest fresh-audit A candidate (67/300 and68/300;
  experimental, high truncation, not universally better on all validation sets).
  Best A release is now explicitly authorized. Original900,750,143-byte artifact
  must first fit via exact lossless recoding; no lossy downgrade is implicit.
- **20%: AutoRound-200**, an unsubmitted trial contender with stronger recorded
  main results than Week2: R36 Qwen-policy91.96% versus Week2's R37 replay88.93%.
  These are different-round observations, not a fresh paired TA-policy win.
  Keep x_gdn/R34 reserves private. Do not publish x_gdn plus a removable adapter:
  that would expose the reserved base despite calling the combination a trial.

`scripts/183_prepare_week5_candidates.py --restore-fit` stages both candidates,
tries exact raw/zlib/LZMA plus byte-shuffling per tensor stream, verifies every
tensor bit and runtime asset after serialization, then restores only size-passing
containers offline. It never uploads, changes the source, shortens vocabulary,
or applies an unmeasured lossy fallback. Staging size reports remain on Pandu.
Decoder assets and all text representation streams are flat uint8 safetensors
tensors. The unmodified TA measurement/visual-zero helpers were exercised on a
fixture: every stream is charged and zeroing leaves the decoded values intact.

Native tiny-Qwen testing denied socket connections and reference-weight loading,
and verified exact BF16 weights, tied vocabulary aliases, predictive embedding
fill, zero visual state and identical logits against a normally loaded HF
reference. Unit tests cover all supported storage dtypes, empty/scalar tensors,
bit-level preservation, corruption checks and conservative accounting. These
are local CPU tests, not a full4B or vLLM0.22 certification.

**Historical preparation gate (now resolved):** receive actual Pandu size/restore
evidence and withhold oversized candidates. AutoRound-200 was rejected; the
compliant protect-down variant replaced it. Standalone submission packages and
public URLs now exist, and both official sample tests passed. Research accuracy
is still not a guarantee under unmasked hidden TA evaluation. The owner's form
receipt remains unconfirmed.

## Pinned evidence

- User-supplied `EfficientAI_Project_instructions.pdf`, nine physical pages,
  SHA256 `00a04bfef78be60c8da9635658c45e58f2eed3fa4720598e42e1de52509d07f5`.
  Read in full; visually inspected entry-point/HF rules and Known Issues.
- User-pasted TA communication: offline decompression, latest one model per
  target, one compression method per model, new weekly paths, no modifications
  after submission and no successful-model resubmissions.
- [Public evaluator](https://github.com/apd10/CS6013Fall_ProjectEval/tree/31e1a8dc7da23ca8d0ce7b6b8f008bb6a5dbaa64),
  branch `public-release`, commit `31e1a8dc7da23ca8d0ce7b6b8f008bb6a5dbaa64`.
  Inspected actual shell pipeline, measurement/visual helpers, Python evaluator,
  YAML, environment template and dependency declarations, not just README.
- Actual submission GitHub checkout at
  `289421f82bb13d4b188a2149db38f5c46b49d2f8` of `safffrron/CS6013`.
  Compared Week01/Week02 Track1_20 and Track1_40 code and entry points.
- Read-only public HF file manifests, without downloading weights:

| Frozen HF repo suffix | Revision |
|---|---|
| `25M2111-Week01-Track1-20-Submission01` | `b852a6a0f3df84acf3b3e38c6c0f8c57c556291b` |
| `25M2111-Week01-Track1-40-Submission01` | `98c94075fa81cf2e3132ec3951d260d1e0b2a49e` |
| `25M2111-Week02-Track1-20-Submission01` | `7724aa2ba5f608b2ba65ee4ba74d4d044124bf58` |
| `25M2111-Week02-Track1-40-Submission01` | `7dd5bb36d059c2c7c22a0652150f923f5a4b4a46` |

Successful historical evaluation is the user's reported observation. It is not
proof of compatibility with this newly supplied evaluator, nor evidence of why
the hidden TA scores matched across compression targets.

## Contract changes

| Area | Frozen Week 1/2 implementation | Week 5 requirement / action |
|---|---|---|
| GitHub folder | `Week02/Track1_20/Submission01` (separate Track2 folders) | `Week05/Compression_20/Submission01`; corresponding target for others |
| HF name | `25M2111-Week02-Track1-20-Submission01` | `25M2111-Week05-Compression20-Submission01` |
| Entrypoints | `code.py` APIs and old conversion wrappers | `compress.py`, `decompress.py`, each accepting `--model_name`, `--checkpoint_path`, `--output_path` |
| Structure | `src/eaimath` plus wrappers | Required `compression/` and `decompression/`, each with `__init__.py`; self-contained sparse-cloned submission folder |
| Offline restore | Old decoder loads the reference base model; B also has remote payload fallback | Use only downloaded checkpoint contents; no reference-model downloads or implicit cache dependence |
| HF contents | README/code/pyproject/results plus compressed artifact | Only runtime-required checkpoint/config/tokenizer/representation files; no README, code or experiment reports |
| Dtype | BF16 restoration | PDF requests FP16; evaluator serves BF16; owner chooses BF16 |
| Runtime | Research vLLM .19.1 / Python3.11 | TA pins vLLM .22.0, Python3.12, Torch2.11/cu129 and Transformers5.16.1 |
| Model architecture | Full conditional-generation restores | Keep `Qwen3_5ForConditionalGeneration` configuration and matching weight prefixes; visual weights zero |

The PDF's generic sparse-MoE wording should not replace our established finding
that the 4B model has dense MLPs. Its operational warning about the multimodal
class/prefixes is the relevant requirement.

The sample form now has one compression-target model and a Track2 checkbox,
not a requirement to publish duplicate Track1/Track2 checkpoint repos. Do not
claim CUDA acceleration from entropy coding alone; a Track2 explanation must
describe credible computation using the underlying low-bit representation.

## Size accounting: do not reuse our research label as certification

`eval.sh` sets `ORIGINAL_TEXT_GB=8.0585`; its measurement helper divides by
`1024**3`, so this is **GiB**, despite the `GB` label. Nominal byte ceilings are:

| Target | floor(8.0585 × 2^30 × target) bytes |
|---|---:|
| 10% | 865,274,848 |
| 20% | 1,730,549,697 |
| 40% | 3,461,099,395 |

This differs from the later research full-HF denominator 9,319,828,096 bytes.
Do not retroactively relabel old experiments or change the running R40 suite.
Add a separate TA-contract eligibility measurement to the final submission.
The published shell records size_frac; it does **not** itself enforce a target
cutoff. That is not permission to submit an oversized checkpoint or assume a
tolerance. Confirm that this text-only baseline is authoritative.

For standard checkpoints the helper sums top-level tensor `numel × itemsize`,
excluding names classified as visual. It does not recursively count our nested
payload objects, generic filesystem bytes or subdirectory adapters. It has
explicit compressed-block support for `CS6013CZ` `.czip` containers. Our
`.ptz` format is not recognized at all; the visual-zero helper also rejects a
directory containing only `.ptz` and sidecars. Old C `.pt` files are nested
objects, not ordinary flat state dictionaries: treating them as correctly
measured solely because the extension is accepted would be wrong.

All learned text information must be charged, including predictor, vocabulary
IDs, scales, codebooks and adapter. Never exploit ignored extensions, nested
structures, auxiliary directories or misleading visual names to undercount.
A possible transparent compatibility encoding is a flat uint8 tensor holding
the complete compressed representation plus explicitly charged side information
in standard safetensors. That would make the actual payload visible to both
helpers; it is a design option, not an implemented or approved Week5 package.
Physical bytes should also be recorded independently.

Illustrative ratios of existing **charged disk bytes**, not actual executions
of the TA helper on a new package:

| Candidate | Existing charged bytes | Fraction of new baseline |
|---|---:|---:|
| R39 full-solution B contender | 1,857,143,781 | 21.4631% |
| x_gdn B reserve (artifact + IDs) | 1,802,430,555 | 20.8307% |
| R39 long-KD A reserve | 900,750,143 | 10.4100% |

R34 mlp4_v24k's artifact alone is 1,776,135,539 bytes, already 20.5268% before
any additional required files. Packaging changes or better lossless encoding
may alter these totals; none of these unchanged files is certified for its
nominal bucket under the new baseline. This does not establish every retained
alternative is oversized. The old Week2 B/C charged files were below the new
nominal ceilings, but those successful models cannot simply be resubmitted.

## Exact serving policy and a vocabulary-policy gap

At the reviewed commit, `configs/eval_config.yaml` and `evaluation/common.py`
use temperature1, top-p.95, top-k20, min-p0, presence penalty1.5,
repetition penalty1, thinking enabled, seed42 **per request**, and
**32,000** output tokens per question. The shell reserves context33,000 and
starts TP1, `--dtype bfloat16`, `--language-model-only`. The prompt explicitly
asks for concise reasoning, exactly one final boxed answer and nothing after it.
Research Qwen-policy scores are more relevant than neutral-policy scores, but
are not equivalent measurements: prompt, seed, 32,768-versus32,000 limit,
server version and output-vocabulary enforcement differ.

The TA request supplies no `allowed_token_ids`. Our research explicitly passes
that restriction, while our restore writes `generation_config.suppress_tokens`.
[vLLM v0.22.0 ModelConfig](https://github.com/vllm-project/vllm/blob/v0.22.0/vllm/config/model.py)
`get_diff_sampling_param` imports a small list of HF sampling defaults that
does **not** include `suppress_tokens`. Do not assume writing that JSON creates
the same output mask in TA serving. Run genuine full-vocabulary serving tests
and inspect the installed runtime before claiming parity. Do not alter the TA
prompt/evaluator or add benchmark-dependent behavior to compensate.

Our old B decompressor calls `load_model(model_name, ...)` and tokenizer loading
before filling compressed weights. Its payload locator can snapshot-download
the old HF repo if files are absent. C restoration likewise starts by loading
the reference model. New reconstruction must initialize architecture from
bundled configuration, fill **all** text state from the submitted representation,
create only specified zero visual state, and copy bundled tokenizer/runtime
assets. `model_name` is informational. An empty HF cache and blocked network
must not change restoration. The required compressor must consume a supplied
local base path and reproduce the stated method without hidden research paths.

## Clarifications and next submission plan

Original clarification questions (owner subsequently resolved these as working
assumptions above; no TA reply claimed and no message sent automatically):

1. Is the published **8.0585 GiB text-only baseline** the authoritative target
   denominator, rather than the full original HF checkpoint size?
2. The PDF says FP16 reconstruction, but `eval.sh` serves BF16. Is BF16 output
   accepted, or is an FP16 checkpoint on disk specifically required?
3. Does “one compression method” permit one documented composite pipeline
   (mixed-bit quantization, vocabulary representation, lossless entropy coding
   and learned correction), as opposed to multiple alternative models in one
   submission? Do not assume that wording prohibits or permits this pipeline.

Preferred direction is a **new, size-compliant 20% trial contender**, preserving
the user's x_gdn/R34 reserves. Do not automatically move an oversized B model
to 40%, expose a reserve, or reuse a successfully submitted Week2 model. Select
the concrete model with the user after the above eligibility issue is resolved.
The owner has now authorized A-best/B-trial staging as recorded at the top.

Then:

1. Build a fresh Week05 folder and minimal public HF payload locally/staged;
   preserve every Week01/Week02 file unchanged.
2. Measure using the unmodified pinned TA helpers and independent complete
   representation byte accounting; verify hashes and finite reconstructed state.
3. Reconstruct with empty cache, offline flags/network disabled, only the local
   downloaded path, and both entrypoint help/argument paths exercised.
4. Run TA-compatible vLLM in its own isolated uv environment on Pandu. This
   does not replace the active `eai` environment or interrupt R40. CUDA toolkit
   version and wheel runtime are not the same; check the host driver before
   asserting that cu129 works. No GPU compatibility test ran on this Mac.
5. Use the exact published serving/request policy, first sample smoke tests,
   then a useful held-out math comparison without research-only token masks.
   A packaging-only change must not silently inherit scores from a different
   reconstructed dtype/output policy.
6. Publish new Week05 paths only after selecting and testing the model. User
   submits the form and signs the honor code; record repository revisions,
   hashes, local results and eventual receipt. Freeze both repositories' weekly
   contents after submission. Public paths are not submission receipts.

The PDF explicitly prohibits AI assistance on the formal project report,
including grammar/spelling edits. Code/research assistance is allowed; keep
this operational work separate from the user's independently written report.
