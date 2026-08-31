# Round 34 — resolved physical capacity and mixed precision

Status: **BUILT, NOT RUN**. Week-4 candidate discovery; no submission is changed.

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
