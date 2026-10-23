# Round46 — verify the repair, then learn its continuation

Built23October2026; **unmeasured**. B/C focus; retain A's R44 improvement.
68 stages, three controls and seven challengers. No submission, frozen-release
change, new environment, checkpoint ceremony or algorithmic-novelty claim.
Starting evidence: [R45 analysis](../r45_verified_repair/ANALYSIS.md).

## What changes, and why

R45 failed to fully evaluate two tied contenders, trained C CE beyond its best
validation point, and never checked whether the witness-conditioned teacher
actually repaired the student's reasoning. Address those three gaps directly.
Do not repeat source downloads, full-embedding swaps or initial student-rollout
generation. This round combines depth on promising models with a different
supervision object: verified continuations of genuine failed attempts.

| Candidate | Experiment | Physical representation |
|---|---|---|
| `b`, `c` | Matched retained parents | R43 tile B / midsem R18 tail C |
| `c_short6` | Retained cheaper C comparison | R44 short2500 uniform6 |
| `b_r45_ce` | Fully confirm dev144/176,6060-token contender | Exact retained R45 B verified-CE |
| `c_r45_witness` | Fully confirm dev150/176,6725-token contender | Exact retained R45 C witness-JSD |
| `c_ce256` | Recover early C CE before validation drift | Original R45 schedule through256 |
| `b_matched_ce`, `c_matched_ce` | Learn canonical solutions to accepted repair questions | Parent + charged BF16-merged rank2/16 correction |
| `b_repair_ce`, `c_repair_ce` | Learn verified continuations from those same questions | Identical ranks, budget and selection rule |

All packages must actually fit: B1,728,000,000B; C3,456,000,000B. No uncharged
adapters, prediction tables or download-on-restore dependencies. New containers
copy unchanged encoded streams from their parent *into the new standalone
file*; this speeds packing without depending on the parent at decompression.
Exact decoded-value checks remain enabled. No old submission code is changed.

## New teacher experiment

1. Reuse R45's226 B/179 C failed training questions and source references,
   with ID/text overlap checks against every evaluation/validation panel.
2. Preserve the complete original student prompt and up to8192 total prefix
   tokens from its reasoning. Stop before `</think>`/EOS and withhold a small
   ending suffix for short attempts. These are prefixes of failed trajectories,
   **not known first-error locations**. At least64 reasoning tokens are needed.
3. Generate one blind and two witness-conditioned teacher continuations per
   surviving question. Only the teacher sees the worked reference/instruction.
   Same short2500 source and decoding, up to8192 new tokens per continuation.
4. Compare first blind vs first witness at equal budget. Report best-of-two
   witness yield separately. Accept only a completed thinking/final response,
   correct boxed answer, at least32 generated tokens and80 reasoning characters.
   This rejects answer-only copies but does **not** certify a proof.
5. Select the shortest qualifying witness continuation per question. Student
   training context is original prompt + student prefix + new continuation,
   at most16384 tokens. No teacher-only reference text enters this sequence.
6. Split by question deterministically; heldout=min(32,max(8,n//5)). Require
   at least64 distinct **training** repairs after the split. Otherwise both
   treatments for that bucket are explicitly rejected as underpowered.

This is a changed premise from the R38/R39 small repair pools and R45's
unverified next-token witness JSD. It can fail through low valid-repair yield,
incorrect reasoning behind a matching answer, or poor transfer to unassisted
inference. Preserve those failures; do not fill a small pool with repeated
examples and call it more independent data.

## Matched training and the early C control

Each canonical/continuation pair uses the same accepted questions, anchors,
512 optimizer steps, seed4601, rank2 B/rank16 C and1e-5→1e-6 cosine LR.
Each optimizer step combines one treatment and one correct-student anchor at
half weight each, with separate backward passes. Only continuation tokens
receive repair CE; erroneous prefix tokens receive none. Up to64 token sites
per sequence mix spaced positions with the ending positions, as in R45.
This is sampled-token CE, not dense supervision of every reasoning token.

Check natural16 validation every128 steps and export the best positive-step
checkpoint under that common rule. Holdout-repair CE is diagnostic only.
Natural validation is reused/exposed, not a pristine heldout benchmark.
Paired arms may select different steps; report those steps and complete curves.
Keep best/final factors and optimizer snapshots every64 steps for interruption.

`c_ce256` retains R45 seed4501, data order,3e-5→3e-6 LR on the original
1024-step cosine horizon and one anchor every fourth step. Stop256 and export
fixed256, saving128/256 factors. Do not call this an independently tuned LR
schedule or claim byte-identical GPU training. BF16 changes are measured after
merging the correction, not inferred from nonzero floating-point gradients.

## Full confirmation, without a nomination funnel

Every eligible contender gets dev176, main560, GSM400 seed4510, and contest63
at seeds4510 and4520. No alphabetical tie-break or single-nominee bottleneck.
GSM uses **one seed** this round, unlike the800-response R45 total; compare
the matching400-response R45 panel. Keep family/question dependence explicit.

Evaluation is full-vocabulary BF16 thinking, temperature1, top_p.95, top_k20,
presence_penalty1.5, repetition_penalty1, max32000 **per question**. vLLM0.19.1,
one logical shard per model. Parallelize different models across GPUs, not
different prompt partitions within one model. This matches supplied R45 runs
and avoids changing the shard population while reusing a control.

Reuse R45 controls/dev responses only when model hash, input-file hash, IDs,
seed, memory fraction, concurrency, dtype, token cap and vLLM version match.
The shared decoder's other policy values remain unchanged. Keep a provenance
receipt pointing to original raw generations; do not duplicate/relabel them as
new samples. Changing generation settings from R45 forces fresh controls.
Already completed R46 stages remain completed on resume; if you change settings
mid-round, read per-stage runtime before treating all runs as strictly matched.

Nominal full roster:50 evaluations,12,620 responses. With matching R45 records,
4,138 responses are reused and8,482 newly generated; repairs add at most1215
teacher continuations before prefix filtering. Underpowered pairs or size
rejections reduce this. No full-size CUDA timing has been measured locally;
wall time depends on repair lengths, training, GPU sharing and control reuse.

The collector includes every candidate, actual byte margins, learning curves,
repair yield, equal-budget teacher comparisons, parent-paired flips,
repair-vs-canonical flips and sampled failure traces. Do not infer a hidden
TA score, benchmark saturation or a proven frontier from development accuracy.

## Run on Pandu

```bash
cd ~/projects/eai-math-kislay
conda activate eai
git pull
unset CUDA_VISIBLE_DEVICES
./scripts/setup_round46.sh
./scripts/run_round46.sh 2,3 data/traces.jsonl
```

Existing eai dependencies are checked, not upgraded. Setup runs a tiny native
Qwen training/export smoke, not a full4B CUDA-capacity certification. Need70GB
temporary free disk and mostly free48GB-class GPUs for training. Defaults
are generation memory0.92/max_num_seqs32. Custom generation allocation:

```bash
./scripts/run_round46.sh 3 data/traces.jsonl --gpu-memory-utilization 0.65 --max-num-seqs 8
```

Those flags do **not** cap PyTorch training memory. One occupied GPU may serve
generation but still fail full-model training. GPU IDs are physical IDs; use
any unique comma-separated list. The optional traces argument is accepted for
familiarity; this design intentionally uses frozen data/r45 instead.

Resume with the same runner command; changing the GPU list is supported.
Completed CPU/GPU stages and decoded copies are reused. Repairs cache each
16-request batch, training each64 steps. No long CPU rebuild on every restart.
After a worker fails, no later job starts; already active independent workers
may finish. Ctrl-C signals only this runner's process groups. A single runner
lock prevents duplicate R46 coordinators. Progress prints at stage completion,
with a30-minute active-worker heartbeat, not a constant ETA stream.

Restore scheduling update: each GPU worker now restores its own input and
immediately starts its evaluation/training command, without waiting for the
other models to finish restoring. Shared training parents are protected by a
per-model lock and decoded once. Lossless zlib/LZMA streams decode using four
CPU threads with bounded lookahead. Sub-byte integer unpacking now reads bounded
three-byte windows instead of materializing bit-plane reduction arrays; outputs
are bit-identical. FP32 matrix arithmetic and BF16 serialization are unchanged.
Restore logs separate lossless,
vocabulary and unpack/merge/write time. `R46_RESTORE_WORKERS=1` restores serial
byte decoding if desired. No extra persistent cache is added.

This is not GPU-native decompression or a GPU reservation. Initial CPU/disk
latency remains, and a lab scheduler/reservation is needed to prevent another
user taking an idle GPU. Do not reserve memory with dummy computation. Apply
the update at the next natural interruption; completed stage IDs, raw outputs,
training snapshots and cached restores are compatible. Stop the coordinator
before pulling and restarting, rather than changing worker code mid-run.

At completion, remove only R46 BF16 decoded copies and optimizer resumes;
keep packages, best/final/early factors, datasets and evidence. `--keep-restores`
disables that final cleanup. Keep R45 raw evidence for reuse provenance.
Do not run old losing-model cleanup against R46 dependencies.

Retained inputs: `checkpoints/r43/packages/b_tile`,
`checkpoints/midsem/packages/c_r18_tail`, `checkpoints/r44/packages/c_uniform6`,
`checkpoints/r45/packages/{b_verified_ce,c_witness_jsd}`,
`checkpoints/r14_qwen3.5_short2500`, and `data/r45`.
Model restore/teacher loading use local files; no original-model download.

```bash
python scripts/239_collect_round46.py
```

Return the three files in
`experiments/rounds/r46_verified_continuations/runtime/`:
`final-evidence.txt`, `evidence.json`, `failure-examples.json`.
Collector runs before final cleanup, so its saved progress can be two stages
short until recollected. `ROUND 46 COMPLETE` is the coordinator completion.

## Research basis and limits

[SCoRe](https://arxiv.org/abs/2409.12917) studies learned self-correction and
highlights offline correction-training distribution/behavior problems. That
motivates using real failed prefixes and a matched control here; this round
does not implement its RL method or inherit its empirical gains.
[RISE](https://arxiv.org/abs/2407.18219) learns from sequential improvement of
attempts. R46 borrows the training-trajectory idea but leaves deployed inference
single-pass, unlike its multi-turn setting. This is outcome-filtered supervised
learning under a compressed-weight budget, not a claim of inventing either
method. Witnesses can leak correct final answers into *training continuations*;
independent unassisted generation is therefore the outcome that matters.

Local verification: native tiny-Qwen forward/backward, unchanged R45 CE-site
selection, continuation masking, exact standalone export after parent deletion,
underpowered/finalized68-stage workflow and interruption/reuse regressions.
No full4B GPU run or official eval.sh verification is claimed by this build.
The full local suite passed468 tests; Python/shell syntax and documentation
link checks passed. These checks do not replace the pending Pandu experiment.
The restore-scheduling/decoder follow-up passed492 tests, including bit-exact
integer decode across widths1–16, parallel/serial lossless equivalence and
cached-worker resume. A local2M-code microbenchmark improved3/5/6-bit unpacking
about1.7–3x; this is not an end-to-end Pandu restoration speedup measurement.
