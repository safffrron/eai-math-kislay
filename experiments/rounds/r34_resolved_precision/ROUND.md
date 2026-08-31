# Round 34 — resolved physical capacity and mixed precision

Status: **GPU EXPERIMENTS COMPLETE; FINALIZATION PENDING**. Reviewed 2026-08-31.
The supplied log reaches 58/60 stages in **6h31m**: all builds and generation
evaluations finished, then the failure-excerpt collector crashed. No Week-4
submission has been changed. [Archived evidence](archived-summary.json) preserves
all eight physical candidates, 24 evaluation summaries, selections, paired
statistics and source-level failure counts. The original design follows below.

## Observed result and decision

**`mlp4_v24k` is the new best observed B candidate under the explicit resolved-HF
weight budget: 507/560 (90.54%) versus R13's 493/560 (88.04%).** It also wins the
matched 65k hard diagnostic 34/60 versus 29/60. This is a useful Week-4 candidate,
not yet a confirmed generalization gain or a frozen submission.

| Candidate | Physical bytes | Gate correct /100 | Checkpoint correct /560 | Decision |
|---|---:|---:|---:|---|
| R13 control | 1,626,481,790 | 90 | 493 | retain historical-budget fallback |
| attn10 | 1,716,179,007 | 87 | not promoted | reject exact arm |
| attn11 | 1,753,648,335 | 86 | not promoted | reject exact arm |
| embed16 | 1,674,624,761 | 88 | not promoted | reject exact arm |
| **mlp4_v24k** | **1,776,135,539** | **93** | **507** | **freeze candidate for confirmation** |
| mix64_activation | 1,757,599,890 | 89 | 501 | positive secondary candidate |
| mix64_fisher | 1,757,037,292 | 91 | 500 | no advantage over activation ranking |
| mix72_fisher | 1,773,400,503 | 90 | 493 | ties control; no benefit from extra upgrades |
| mix64_fisher_a9 | 1,810,896,345 | 89 | not promoted | reject exact arm |

All eight passed actual packed-layout checks: 96 MLP and 72 GDN GPTQ tensors;
all GDN projections are W4, and MLP W3/W4 counts match each requested plan.
This is physical generation evidence, not a proxy-only screen. There is no
observed GPU evaluation failure in the pasted log.

### What improved, and what did not

| Matched n=560 metric | R13 | mlp4_v24k |
|---|---:|---:|
| Accuracy | 88.04% | **90.54%** |
| Mean output tokens | 7,939.47 | **6,858.91** |
| Truncated responses | 29 | **16** |
| Finished but wrong | 38 | 37 |
| High-tail-repetition failures | 17 | **9** |
| Accuracy among finished responses | 92.84% | 93.20% |
| AIME25 correct | 16/30 | **19/30** |
| HMMT Feb25 correct | 12/30 | **13/30** |
| MATH500 correct | 465/500 | **475/500** |

The candidate generates **13.61% fewer tokens** and reduces truncation by
44.8% relative. Most aggregate improvement is associated with completion:
there are 13 fewer truncations but only one fewer finished-wrong response.
MATH500 supplies ten of the fourteen net additional answers and eleven of the
thirteen fewer truncations. Conditional MATH accuracy is almost unchanged
(96.27%→96.15%). AIME is different: seven truncations remain, but three more
finished answers are correct. Thus “only termination improved” would also be
too strong. Aggregate counts cannot identify the mechanism of each paired flip;
the corrected collector supplies bounded actual gain/regression excerpts.

At 65k, the candidate gains **five hard answers**, with AIME 15→18 and HMMT
14→16. Truncations fall 7→5, finished accuracy rises 54.7%→61.8%, and mean
tokens fall approximately 24,463→20,730 (15.3%). The gain therefore does not
reverse when more decoding budget is available. These 60 problems overlap the
checkpoint; this is a useful horizon diagnostic, **not independent holdout**.

The paired n=560 comparison is 32 candidate-only versus 18 R13-only answers
(50 discordant; exact two-sided McNemar **p=.0649**). The hard diagnostic is
9 versus 4 (**p=.2668**). Neither crosses .05 even before accounting for
candidate selection and repeated benchmark use. Positive point estimates and
three positive source deltas warrant confirmation, not a statistical victory
claim. R13's n100, n560 and hard-tail aggregate results match R33; we have not
received full cross-round response hashes to assert bytewise identity here.

### What this says about the search

1. **Physical capacity is useful, but the winning ablation is confounded.**
   `mlp4_v24k` changes MLP W3→W4, embedding W8→W4, and output vocabulary
   30k→24k together. We cannot attribute all improvement to MLP precision or
   claim a smaller vocabulary is beneficial. It uses 149,653,749 more bytes
   than R13 (9.20% more), so this is not a same-budget compression-efficiency win.
2. **The previously size-rejected attention premise received its real test.**
   W10/W11 now fit but lose the gate (87/86 vs 90); BF16 retained embeddings
   also lose (88). This rejects those exact recipes, not all attention or
   embedding protection. No checkpoint score is fabricated for non-promoted arms.
3. **Fisher module ranking is not validated as the superior allocator.**
   Activation top64 scores 501, Fisher top64 500. Fisher top72 reduces loops
   further but increases finished-wrong answers to 50 and scores only 493.
   More W4 modules and better termination are not monotonically better accuracy.
   The tested moment heuristic is not the full ScaleBITS algorithm.
4. **The n=30 screen would have picked badly.** The eventual winner was just
   26/30, while embed16 and mix72 were 28/30. Giving every size-valid candidate
   n=100 preserved the winner. Do not restore a hard n=30 elimination gate here.
5. **This is not a newly invented algorithm.** It is an experimentally useful
   calibrated-precision/vocabulary trade-off using our existing GPTQ, predictor
   and zlib representation. Earlier novelty claims remain separate.

### Budget, retention, and next decision

The winner is **19.057600% of 9,319,828,096 bytes**, leaving **87,830,080
bytes** below R34's 1,863,965,619-byte ceiling. It exceeds the historical
1,682,400,000-byte ceiling by **93,735,539 bytes**. Do not silently classify it
as eligible under both denominators. Official acceptance of the resolved-weight
interpretation remains external; R13 stays the smaller fallback. C was not
retested, and Week-1/2 submissions are unchanged.

First preserve and independently confirm this exact candidate before using new
data to tune it. If another capacity experiment is authorized, the most
informative depth test is fixed MLP4 with **vocabulary 24k/30k × embedding W4/W8**,
measuring physical bytes before generation. The 87.83 MB headroom motivates
this controlled test; it does not guarantee all four combinations fit. Do not
rerun the same Fisher top-k or W10/W11 arms without a changed premise.
Corrected larger-population true-tail learning remains an independent open
lane; R34 performed no SFT or adapter training. A faithful canonical AutoRound
comparison on the chosen layout also remains untested; the homegrown moment
rankings do not close learned rounding. No Round-35 suite is built by this
analysis/logging update.

### Collector failure and CPU-only completion

`paired()` returns `shared: 560` as well as three ID lists. The collector
passed that integer to its excerpt selector, causing `TypeError: 'int' object
is not iterable`. The fix explicitly selects the three ID-list groups, saves
the live archive atomically, and labels old log errors as historical matches.
Tests exercise the real collector, not only a mocked runner.

**No GPU restart or rerun is needed.** From the repository root on Pandu:

```bash
git pull --ff-only
conda activate eai
./scripts/run_round34.sh --finalize-only
```

This verifies saved snapshot hashes, candidate artifact hashes/sizes/layouts,
all 24 required evaluation populations and accuracies, frozen selections, and
the progress manifest. Only after successful collection does it remove the
allow-listed R34 `sources/`, `gptq/`, and expanded BF16 `restores/`, then mark
60/60. Physical `.ptz` artifacts, vocabulary exports, plans and raw generations
remain intact. The removed intermediates are reproducible from retained inputs;
the operation is not a backup of them. Missing or changed evidence fails closed.
It never runs GPU preflight, builds, training, or generation. Repeat safely if
interrupted; old runner.log tracebacks remain historical evidence.

The supplied log did not include candidate SHA256 values, the Fisher capture
report, or raw failure excerpts; the archive marks these missing rather than
inventing them. The finalization command will report them from the server.
Status remains finalization-pending until that success is observed. The actual
6h31m runtime to reporting was substantially below the original 18–36h planning
range; use observed phase timings for future estimates, not that old envelope.

## Why this round

Round 33 establishes a reproducible comparison mode, not a new winning model.
R13 scores 493/560; the selected preference adapter scores 485/560. The
preference experiment had only 33 unique negatives and held out 32, leaving one
training pair per pure preference arm. This is a population/split failure, not
evidence that preference learning is exhausted. See
[Checkpoint 15](../../../docs/checkpoints/CHECKPOINT-15.md) and the
[Week-4 survey](../../../docs/research/WEEK4-FRONTIER-SURVEY-2026-08-31.md).

There is a separate high-leverage omission: the official BF16 weight files at
the frozen Qwen revision occupy **9,319,828,096 bytes**, already resolved in
Round 27. The TA's “fraction of the original checkpoint” wording supports using
those weight-file bytes rather than our historical 8.412 GB text-only estimate.
Round 34 explicitly tests that interpretation; it does not claim the TA has
separately confirmed this denominator. All reports retain both ratios.

The resulting 20% ceiling is **1,863,965,619 bytes**, 181,565,619 above the
historical 1,682,400,000. Non-weight repository files are excluded from the
denominator. Old round defaults, Week-1/2 artifacts and submission repositories
remain frozen. Each candidate is a self-contained physical `.ptz`: exact GPTQ
codes, scales, vocabulary IDs, token predictor and necessary model tensors are
inside the artifact. The adjacent keep-ID JSON is an export of already-charged
embedded IDs, not new model information. GPU BF16 restores are temporary.

## Eight candidates

All start from the **same retained short2500 source**, use group size 128,
128 train-only GPTQ calibration traces of at most 4096 tokens, GAR, seed 0,
and zlib level 6. Protected GDN scalars/norms remain BF16. Output vocabulary is
30,000 unless stated; those seven arms reuse R13's **exact** retained-ID file
instead of reranking vocabulary. The 24k arm deliberately rebuilds its smaller
train-only set. The token-string predictor fills omitted input rows.

| candidate | what changes from the R13 representation | purpose |
|---|---|---|
| `attn10` | full attention W8→W10 | formerly size-rejected, never evaluated |
| `attn11` | full attention W8→W11 | deeper attention protection |
| `embed16` | retained embedding/output rows W8→BF16 | isolate vocabulary-head precision |
| `mlp4_v24k` | all MLPs W3→W4; embedding W4; vocab 24k | broad capacity vs vocabulary trade-off |
| `mix64_activation` | 64/96 MLP projections W4, remaining 32 W3 | input-activity ranking |
| `mix64_fisher` | 64/96 MLP projections W4, remaining 32 W3 | input × output-gradient moment ranking |
| `mix72_fisher` | 72/96 MLP projections W4, remaining 24 W3 | nested depth: eight further upgrades |
| `mix64_fisher_a9` | same Fisher top64 plus full attention W9 | combine MLP and attention protection |

Full-attention and embedding changes use the established fake-quantize/repack
path. MLP and GDN projections use calibrated GPTQ, including **both** W3 and W4
modules inside mixed candidates. Unsupported W10/W11 are never passed to GPTQ
kernels. Every plan explicitly lists all 96 MLPs; the actual packed layout is
checked for 96 MLP + 72 GDN = 168 GPTQ entries and exact requested widths.

The ranking cache is captured **on the restored quantized R13**, not the clean
source: 64 train-only traces, max 2048, seed 3401. Its loss uses the retained
30k output vocabulary, masking unrepresentable targets and reporting how many
were skipped. Input IDs remain unchanged. Activation ranking is mean input
second moment; Fisher ranking multiplies mean input and output-gradient second
moments. This is a coarse module proxy, **not a faithful ScaleBITS implementation**:
there is no signed quantized-state weight gradient, tile-level score, or
progressive rescoring here. Those remain open research, not completed experiments.

## Measurement contract and promotion

1. Audit dependencies, immutable inputs, R13 SHA and explicit denominator.
2. Restore R13, capture quantized-state statistics, freeze both nested plans.
3. Build the eight physical candidates in waves across all supplied GPUs.
4. Every physically valid candidate gets n=30 **and** n=100; no noisy small-screen
   elimination. R13 gets a fresh n=100 baseline in the identical runtime.
5. Freeze top four by gate accuracy, parse rate, lower truncation, lower tokens,
   then lexical ID. Those four and R13 get n=560.
6. Freeze the strongest checkpoint candidate before the 65k hard-tail diagnostic.
   Evaluate it and R13 on the 60-problem termination-development snapshot.
7. Collect physical/layout checks, paired flips and exact McNemar statistics,
   dataset breakdowns, failure taxonomy and bounded gain/regression excerpts.

All main evaluations use `VLLM_ENABLE_V1_MULTIPROCESSING=0`, non-eager vLLM,
temperature 0, seed 3401, RP 1.20, explicit Qwen stop IDs, and **32,768** output
tokens. Only the final diagnostic uses **65,536**. There are no seed-based
pseudoreplicates. The n=30 rows overlap the gate; none of these counts are added
as independent observations. The legacy holdout remains untouched. A fresh
Week-4 confirmation is still needed before claiming a generalization gain.

The runner rejects missing/duplicate/wrong IDs and mismatched aggregate counts
after each merge. Resume must preserve trace/snapshot hashes, GPU **count**, and
memory utilization; physical GPU IDs may change. This avoids mixing scheduling
contracts within the comparison. Same-setting runtime reproducibility was
observed in R33, not guaranteed across different hardware/software versions.

## Runtime, progress, retention

- Pass any nonempty comma-separated list of unique physical GPU IDs. Builds
  use one GPU per simultaneous candidate; evaluations shard examples across all
  supplied GPUs. These are not tensor-parallel model shards.
- Default vLLM utilization is **0.92**, with continuous batching; no 50% cap.
  This reserves memory capacity, not a promise of 92% compute occupancy. Packing,
  compression and I/O still have CPU-bound periods.
- **60 tracked stages**, including conditional stages which are explicitly
  skipped. Rough planning range: **18–36 hours on two RTX 6000 Ada GPUs**;
  compilation, candidate output lengths and CPU packing may move it outside
  this range. The initial manifest ETA is a serial upper-work estimate and falls
  after parallel builds and promotion skips; it is not a benchmark.
- Stage transitions plus a 30-minute heartbeat; set
  `ROUND34_HEARTBEAT_SECONDS=3600` for hourly heartbeats.
- No new dependency packages are installed. Setup checks the existing verified
  eai environment; GPU compatibility still requires the Pandu run.
- Source/GPTQ intermediates are removed after each successful physical build.
  Expanded BF16 restores are removed after evidence collection. Physical
  candidates, small plans, reports and all generations are retained for Week 4.
  No other round, training data or submission artifact is deleted.
- Interrupted builds/responses resume from completed files. Size rejections
  are explicit evidence and skip generation, not fatal unexplained failures.

## Commands on Pandu

```bash
cd ~/projects/eai-math-kislay
git pull
conda activate eai
unset CUDA_VISIBLE_DEVICES
./scripts/setup_round34.sh
./scripts/run_round34.sh 2,3 data/traces.jsonl
```

Use the same last command to resume (same GPU count; IDs may differ). Inspect:

```bash
python scripts/49_round_progress.py show --state .work/r34/progress.json
python scripts/135_collect_round34.py
```

Paste the complete collector output. It includes the internal evidence needed
to decide whether any improvement came from completion, actual solved errors,
precision placement, or simply more bytes. No preference/SFT training is part
of this round; the corrected larger-population learning lane follows after this
physical result so we can attribute any gain.
