# Round 52 — final entropy and capability-preserving frontier

Status: **BUILT — AWAITING PANDU RESULTS**

17 November 2026. Track 1 A10% / B20% only; final deadline November23,
23:59 as announced. No C sweep, submission mutation or automatic upload.
This is a research campaign, not a promise of first place or literature exhaustion.

## Why these experiments

R51's B QTIP-out4 parent and sparse32 challenger both achieved93/189 HMMT-dev
responses (63 questions, three seeds). Nov scores were13/30 and15/30. A's
parent managed4/189 and0/30. Dense CE improved its own loss while degrading
generation. Twenty-seven B-AQLM projection fits ended worse than initialization.
See [R51 analysis](../r51_dense_contest/ANALYSIS.md). Therefore:

- A gets genuinely different **entropy-constrained representations**, rather
  than further long CE on a collapsed starting point.
- B gets both new representations and **small capability-preserving changes**.
- Deletion masks change which existing weights survive. Output-aware recovery
  changes only the last one/four blocks, with a frozen language-model head.
- HMMT generation, not calibration MSE or validation CE, decides continuation.

## Implemented coverage and attribution

| Family | Candidates | What actually runs | Important boundary |
|---|---|---|---|
| WaterSIC | `a_water`, `b_water` | Pinned author covariance-aware step-size/SIC/rescaler core; actual categorical ANS streams | Native-Qwen layer adapter, not the complete author CLI or joint attention-weighted epsilon search |
| WaterSIC + Qronos | `a_water_drift`, `b_water_drift` | Same core with teacher/student cross-covariance, student receives preceding quantized body layers | Block-prefix body drift; source embeddings during calibration; no within-block sequential recalibration or residual compensation |
| GPTQ-Babai / HPTQ-style | `a_hptq`, `b_hptq` | Author `all_e` entropy-selected scales and unclipped GPTQ/Babai loop | ANS instead of Huffman; not SSQR; no silent int16 clipping |
| AQLM best iterate | `a_aqlm_best`, `b_aqlm_best` | Author residual k-means/full-XTX beam; compare actual BF16 reconstruction after every fit update, keep best including initialization | Explicit R51 reopen: LR1e-4 instead of1e-3, best not last; not a new PV sweep |
| B residual interpolation | `b_sparse_quarter`, `b_sparse_half` | Scale only R51 sparse32 outer residual by.25/.5 | Cheap endpoint interpolation; baseline and full update retained |
| Deletion Tuning | `b_delete_ce`, `b_delete_anchor`, `b_sparse_delete`, `a_new_delete` | Pinned differentiable-mask class; MLP gate projections only; Wanda prior; soft→hard schedule; surviving BF16 values unchanged | Full compressed parent PLUS masks counts. Not an independent compression to10%. Our data/label schedule and optional parent KL differ from paper |
| Output-aware recovery | `b_output_kl1`, `b_output_kl4`, `b_output_hidden1`, `b_new_output` | Rank8 merged-weight residuals, final1/4 native blocks; full-vocab source→student KL through their respective frozen heads | LFQ-inspired objective, **not** a reproduction of AutoRound-LFQ. Hidden-state control isolates output-objective benefit |

Ten build arms and eight recovery trajectories, up to18 learned exports.
Two deletion trajectories export32/128/256; all others32/128. Deletion on A
requires a new size-valid A build scoring at least3/63; otherwise explicitly
unrun. Output recovery on a new B representation requires at most3 answers
below retained B on matched dev. These are compute-allocation rules, not proof
that excluded approaches can never improve.

The source body is retained R14 `short2500`; embeddings/predictor/protected
parameters come exactly from each compressed parent. No claim that this is
unmodified original Qwen or full paper-identical quantization.

## Physical accounting

Conservative ceilings remain864,000,000 bytes(A) and1,728,000,000(B), not
nominal bits/weight. Entropy builders aim for850M/1710M, deduct actual encoded
embedding/protected overhead, reserve metadata space, and measure ANS symbol,
probability, scale and live-column bytes. Per-layer rates adapt only to bytes,
not test answers. Up to five rate attempts; inability to fit is an explicit
physical rejection, not a substituted codec or a failed GPU job.

ANS uses pinned `constriction==0.4.2`. Decoder symbols, probabilities, int32
alphabet, FP32 scalers and streams are included in the standalone package.
Lossless stream reuse copies bytes into the new package; it is not an external
reference to the parent. Integer and container roundtrips are checked. Actual
BF16 decoded weights are authoritative; no claim that lossy quantization is
lossless. All package-directory bytes, including reports, count.

## Data, objectives and selection

Reuse the exact R51 R1/QwQ verified-answer corpus,1536 training /64 validation.
No new multi-day teacher generation. HMMT Feb2025/Feb2026 dev63 is exposed
development; November30 and old hard128 are exposed confirmation. Add128
hard Omni questions filtered against historical questions and all R51 splits
using the existing exact/shingle exclusion. This is not proof of semantic or
pretraining independence. No evaluation solutions enter training.

PTQ:32 training traces,4096-token prefixes,256 uniformly spaced positions per
trace. Full covariances, one native layer's fields at a time, no disk Hessian
archive. Every completed projection is resumable. AQLM books3/4(A body/attention)
and6/8(B), two epochs,12 continuous updates/epoch, beam4, group16.
Each fitted projection records actual BF16 relative weight error and output NMSE
on up to512 calibration sites; these are explicitly TRAIN diagnostics, not a
held-out metric or an accuracy gate.

Deletion:16 training prefixes initialize Wanda scores;32 gate matrices only.
Author prior strength3, initial deletion prior1/2048, sharpness100→1000,
negative weight-norm penalty1e-5 decaying to zero, FP32 mask logits, AdamW1e-4.
Four-sequence accumulation, <=16,384-token input,256 uniformly spaced actual
completion CE labels per example. Parent-anchored variant adds full-vocab KL
at64 sites; no second teacher needed. Hard/soft validation CE and deletion
counts are diagnostic, not selectors. Hard masks are what generation evaluates.

Output recovery: frozen source4B is the reference, **not** the stronger-data
R1/QwQ generator. Rank8, AdamW3e-5, last1/4 blocks, <=30,720-token input and64
uniform completion positions. Source and student may have different head
weights, both used correctly in KL. The inherited dataset max is below30k;
the cap is not claimed as actual exposure. The hidden-state control uses the
same parent/depth. No inference-time teacher or changed generation policy.

Evaluate every size-valid start and snapshot on dev63, T1,32,000 output
tokens/question, thinking on, top_p.95/top_k20/presence1.5/repetition1,
BF16/vLLM. These inherited local sampler settings are **not** a new claim about
the final TA sampler. At first snapshot, stop a trajectory that loses at least
max(3,ceil(.2×parent-correct)) answers; keep measured evidence. No score zero
is invented for unrun arms. Also stop oversized exports.

Freeze top two additional distinct contenders per bucket by dev
correct count, then bytes/name; always include retained A/B and sparse32.
Evaluate frozen finalists on two more dev seeds, Nov30, old hard128 and new
hard128. No best-of-three voting: report mean single-attempt accuracy and
paired flips, with correlated-seed caveat. Confirmation does not automatically
change nomination. The submitted B tile and R46 B contender also receive a
matched dev control screen if retained locally, and can take a finalist slot
if they outrank new builds. Distinct snapshots of one trajectory share a slot.

## Commands

```bash
cd ~/projects/eai-math-kislay
conda activate eai
git pull
unset CUDA_VISIBLE_DEVICES

./scripts/setup_round52.sh
./scripts/prepare_round52_cpu.sh
./scripts/run_round52.sh 2,3
```

Setup/CPU preparation can run while GPUs are busy. Setup adds only the pinned
ANS dependency if absent; it verifies the established core stack unchanged.

Startup fix18 November: NumPy2 reshapes `np.unique(..., return_inverse=True)`
for matrix input, whereas constriction's ANS encoder accepts a rank1 int32
stream. Explicit C-order flattening fixes the ambiguous ndarray-cast error
without changing decoded weights/stream ordering or downgrading dependencies.
See [NumPy's documented change](https://numpy.org/doc/stable/reference/generated/numpy.unique.html)
and [the ANS API](https://bamler-lab.github.io/constriction/apidoc/python/stream/stack.html).
Setup records NumPy and tests multidimensional/strided streams first.
Hotfix validation:18 R52 tests and the full native CPU smoke pass on both
NumPy1.26.4 and2.2.6; full repository suite694 passed,9 skipped on NumPy1.
If CPU preparation already printed success after this setup failure, its
manifest is valid and reusable: rerun setup, then the runner, not preparation.

Author repositories go under ignored `.work/r52/vendor`; AQLM reuses its pin.
No source install of another CUDA/Transformers/vLLM environment.

After interruption, **only** rerun `./scripts/run_round52.sh 3` (or another
available GPU list). Do not rerun old rounds, delete caches, or change data.
Successful controls reuse exact R51 model/panel/seed/runtime contracts, with
linked immutable generations. Completed jobs are filtered before subprocesses
start. Training resumes from every8-update state, PTQ from each projection,
evaluation from each8-question saved batch. In-flight work since that save may
repeat. An unchanged setup skips CUDA smoke; the first run executes real tiny
CUDA calls before full builds. Memory option affects evaluation KV allocation,
not a blanket cap on training:

```bash
./scripts/run_round52.sh 3 --gpu-memory-utilization 0.70 --max-num-seqs 16
./scripts/run_round52.sh --plan
python scripts/287_collect_round52.py
```

Independent jobs continue if one fails; later phases wait until failures are
resolved. Failure tails print immediately. Heartbeats every10 minutes plus job
transitions. No job reserves idle GPU memory to exclude labmates. Full-model
training still needs sufficient free VRAM; the vLLM setting cannot make a
48GB training job fit into a heavily occupied GPU.

## Storage and handoff

Local validation:676 repository tests passed,9 skipped; tiny32-layer native
Qwen with200 entropy-coded projections passed offline BF16 reload, deletion
and output-KL backward, two-stage optimizer resume and standalone exports.
Shell syntax, lint and local Markdown links passed. The Mac has no CUDA:
actual CUDA/Babai kernels and full4B memory capacity are not locally certified.

Keep every old frontier/fallback. Only R52-owned reproducible BF16 restores,
completed projection duplicates and completed/stopped optimizer states are
removed. Interrupted optimizer states remain. Plan roughly80–120GiB additional
space with two concurrent workers (more with four), dependent on retained
arms; no fixed runtime promise. Eight complete PTQ builds are substantive work,
not proxy scores. Keep time before November23 for final packaging and official
offline evaluation; successful local research does not check the form's flag.

Send `runtime/evidence.json`, `failure-examples.json`, `final-evidence.txt`, and
`analysis-details.tar.gz`. Full raw generations stay on Pandu; failure excerpts
give local paths, first3000 and final5000 characters, not full reasoning proof.
The collector includes physical sizes, all calibration iterations, learning
histories, hard/soft mask validation, skipped decisions, paired wins/losses and
finalist hashes. No frozen submission or final selection is changed by this run.

## Source pins and remaining open work

- [WaterSIC paper](https://arxiv.org/html/2603.04956v2),
  [author code](https://github.com/egorlifar/watersic), `f837398c4a3c0287a2296817791577c34fcbb5e9`.
- [Deletion Tuning paper](https://arxiv.org/html/2611.10866v1),
  [author code](https://github.com/agentic-learning-ai-lab/deleting-weights), `94f0340ebb574f95bb41d844165253a6785e215e`.
- [GPTQ-Babai paper](https://arxiv.org/html/2507.18553v4),
  [author code](https://github.com/IST-DASLab/GPTQ-Babai), `02d915ef1c6493f971732718746e723edd592c06`.
- [LFQ](https://arxiv.org/html/2605.29756v1) motivates the output-objective
  comparison, not an implemented author AutoRound integration.
- [AQLM](https://github.com/Vahe1994/AQLM), `e79a896ed6656fe4ed06193d42d004e7d0bbdbb2`.
- [ANS library](https://bamler-lab.github.io/constriction/), version0.4.2.

EntQuant, HESTIA, Tequila, WinQ, GuidedQuant, WISD/OnQ and full author LFQ remain
open, not “exhausted.” Deadline choice: prioritize two new physical integer
representations, asymmetry, best-iterate repair, deletion and output-space
recovery over several inadequately funded large-training reproductions. See
the [literature audit](../../../docs/research/LITERATURE-GAP-AUDIT-2026-11-12.md).
