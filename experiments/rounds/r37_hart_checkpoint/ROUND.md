# Round 37 — full-prefix HART-Q checkpoint, revision 2

Status: **built and locally tested; awaiting Pandu evidence**

7 September runtime update: Pandu stopped at the pre-rollout long-prefix audit,
not during an experiment. BF16 cached replay differed from full replay by up
to 3.54% in GDN readouts at 15,631 tokens. The fallback now rejects that cache
path and uses complete-sequence replay (`prefix_chunk=-1`), keeping the 2%
check unchanged. Full replay repeats must themselves pass reproducibility.
Teacher targets use absolute suffix positions; student full replay uses
non-reentrant gradient checkpointing, including readout hooks on recomputation.
This fallback changes the gradient horizon: gradients traverse the full prefix,
with losses still restricted to selected suffix positions. It is slower than
cached truncated backpropagation; the earlier runtime estimate is not validated
for this mode. No data or completed experiment needs discarding at this stop.

**Checkpoint policy:** per the user's latest instruction, no automatic narrative
checkpoint after R37. Keep recording all outcomes, but write the next checkpoint
only after establishing a new frontier. A completed run is not a breakthrough.

Revised: 7 September 2026

Band: **Bucket B / 20% resolved-weight ceiling**

Evaluation: thinking on, temperature `1`, `max_new_tokens=32768` per question

## Why this is the next experiment

R34 remains the retained project frontier. R36's early-layer graft improved
the reused MATH-heavy score by two neutral-T1 answers, then lost 20/335 on
RIMO through worse termination. `x_gdn` scored 498/560 versus R34 491/560 but
was not nominated for that hard audit. Local compression objectives have not
reliably predicted long-reasoning accuracy. This does **not** establish that
all compression strategies, or the benchmark's hard portion, are exhausted.

This round preserves R34's physical representation and learns on the **actual
late trajectories visited by the compressed model**. It compares ordinary
distillation, downstream residual matching, a native GDN readout loss, and a
hazard/termination objective. These are fixed-rank LoRA recovery experiments,
not a faithful direct-code LAQuant reproduction or a proven new algorithm.

The [construction audit](../../../docs/research/ROUND37-CONSTRUCTION-AUDIT-2026-09-07.md)
records the reproduced cache-backward error and the methodological changes.
No prior experimental result is retroactively invalidated by that finding.

## What changed from revision 1

- Autograd-safe native recurrent-cache updates, explicit position IDs, and
  real Qwen/PEFT forward/backward tests replace reliance on import-only tests.
- The real BF16 teacher and restored R34 receive numerical prefix checks
  **before rollout**. Teacher caching and each training worker recheck the
  actual longest visited path. Chunked replay must agree with full replay
  within 2% relative logits/readout error; a single-prefill fallback is tried
  before selecting complete-sequence replay if both cached routes fail. Prefixes
  are never silently cropped to make the test pass.
- Exact vLLM token IDs are stored, including stopping tokens. Decoded text
  is not stripped and re-tokenized for training.
- Independent train/validation window quotas prevent validation failures
  from crowding out training failures. Correct repeated mathematics is never
  an unlikelihood negative; sparse repeated notation is not classified as a loop.
- A matched GDN-only KD control removes the rank/scope confound. The all-module
  lookahead arm changes only hidden-state loss, not entropy weighting too.
- Step zero participates in validation selection. BF16 factor rounding and
  the merged BF16 model are separately validated; zero-effect updates are
  reported as unchanged and skip expensive duplicate generation.
- Hard-dev100 precedes nomination. Both hard audit suites get **two seeds**,
  and `x_gdn` is eligible to win rather than being treated only as a control.
- Revision-2 outputs have separate directories; existing revision-1 evidence
  and weights are not overwritten or reused as if the protocol were identical.

## Data and training contract

The teacher is the retained BF16 `short2500` model. R34 `mlp4_v24k` is the
adapter base; R36 `x_gdn` and Week-2 R13+JSD are the other controls.

Training problems come only from verified traces after excluding problems in
`data/r27_reset` and `data/r36`. Freeze 384 IDs: 320 training and 64 validation.
Two R34 T1 rollout policies produce 768 paths. The builder independently selects
up to **256 training / 64 validation windows**, prioritizing distinct failed
problems and reserving a quarter for correct anchors when available.

Each window has at most 1,024 tokens. Its entire preceding token sequence is
replayed without gradients when cached parity passes, and gradients pass through the suffix. This is
truncated backpropagation through the real prefix state, **not** end-to-end
backpropagation across 32k tokens. When the cache is rejected, the explicitly
reported full-sequence fallback instead backpropagates through the full context.
Up to 96 positions per window retain
teacher top-128 distributions plus a residual probability category, downstream
hidden states and GDN readouts. Memory does not grow to 1,023 teacher positions
merely because a window loops.

All arms share the same data, seed 3703, rank-scaled LoRA alpha, learning rate
`5e-6`, accumulation 8, cosine schedule, no dropout or weight decay, and up to
32 optimizer steps. Validation occurs at step zero, every seven steps, and the
end. If there are fewer than 16 distinct training failures or four validation
failures, the evidence marks the hazard experiment underpowered; it must not
be used to claim that failure-conditioned learning is exhausted.

## Six learned arms and three retained controls

| Candidate | Scope / rank | Comparison |
|---|---|---|
| `kd_all_r8` | MLP + GDN, r8 | on-policy teacher-distribution control |
| `lookahead_all_r8` | MLP + GDN, r8 | KD + 0.05 downstream-hidden cosine loss |
| `gdn_kd_r16` | GDN, r16 | matched recurrent-only KD control |
| `gdn_state_r16` | GDN, r16 | recurrent KD + 0.10 GDN-readout cosine loss |
| `hart_gdn_r16` | GDN, r16 | state arm + confidence/hazard weighting, loop unlikelihood, correct anchors |
| `hart_joint_r8` | MLP + GDN, r8 | combined hidden/state/hazard objective |

The first two pairs isolate one objective change each. The HART arms test a
**bundle**, not separate causal attribution to every constituent term.

MLP scope means `gate_proj`, `up_proj`, `down_proj`; GDN scope means
`in_proj_qkv`, `in_proj_z`, `out_proj`. Full-attention projections and the small
GDN `in_proj_a/b` controls remain frozen. The native readout is captured at
the last GDN output projection before each full-attention block. It is a
state-readout proxy, not the complete recurrent matrix.

HART uses normalized low-entropy teacher weighting, loop/tail hazard weights,
0.10 repeated-token unlikelihood on failed paths only, doubled correct-anchor
weight, and 0.05 observed-token cross entropy on successful paths, including
the stopping token. Correct anchors provide a behavioral constraint; this is
not a mathematically guaranteed trust region. Correctness and loop labels can
still be noisy, and a teacher can also be wrong on a student-visited prefix.

## Evaluation, selection and uncertainty

Only T=1, thinking and 32k are confirmed by the TA. We retain two transparent
policies instead of silently choosing favorable undisclosed settings:

| Policy | top-p | top-k | repetition penalty | presence penalty |
|---|---:|---:|---:|---:|
| neutral TA proxy (`ta`) | 1.0 | -1 | 1.0 | 0.0 |
| Qwen-card robustness (`qwen`) | 0.95 | 20 | 1.0 | 1.5 |

1. Every changed, physically valid model gets the n=100 gate under both policies
   and **hard-dev100 under neutral T1**. The top three trained arms are ranked
   by hard-dev accuracy; gate neutral/Qwen accuracy and truncation break ties.
2. Those three plus R34, `x_gdn` and Week-2 B receive n=560 under both policies.
   The nominee is the strongest hard-dev result among `x_gdn` and the trained
   finalists, requiring **each** n560 policy to stay within 1.5 points of its
   corresponding R34 result. This does not average away a neutral-T1 regression.
3. R34, `x_gdn` and the nominee receive RIMO-audit235 with seeds 3706/3716 and
   contest63 with seeds 3707/3717. The nominee is frozen before these runs.
4. The collector reports per-seed paired gains/losses, exact McNemar results,
   and 95% bootstrap intervals that resample **questions**, keeping both draws
   for one question together. Two seeds are not 2× as many independent questions.

RIMO335 is split 100/235 once with seed 3710, before revised scores exist.
**All 335 IDs were exposed in R36; neither split is a fresh holdout.** Contest63
was also previously used. These are operational development/confirmation
partitions. A publishable generalization claim needs a genuinely new sealed set.

A replicated gain means positive RIMO net in both seeds, nonnegative contest
mean net, and the n560 safety filters. The collector distinguishes a provisional
gain from a promotion supported by a positive RIMO 95% lower bound. Small gains
are retained for analysis, not dismissed as evidence the idea cannot work.
Intervals are conditional on two fixed seeds and do not remove adaptive reuse.

## Physical representation and lossless codecs

The ceiling remains **1,863,965,619 bytes** under the explicit resolved-HF-weight
interpretation. Base artifact, vocabulary IDs, adapter weights, configuration
and adapter side files are charged. Above-ceiling representations cannot be
evaluated as in-bucket candidates. This round does not modify frozen submissions.

After training, a CPU bake-off tests zlib-9 and LZMA-6/9 against current zlib-6.
Every stream must preserve the same recursive tensor hash; only an exact saving
of at least 20 MB is retained. This can free bytes but cannot improve accuracy.
It is not semantic-context ANS. Codec work no longer delays the initial GPU
learning path. Nonwinning codec trials and final expanded BF16 restores are
removed; retained artifacts, small adapters and raw evidence remain.

## Operations and expected workload

The revised runner has **109 stages**, including conditional stages marked
skipped. Maximum generation workload is about **11,976 responses**, not 109
independent algorithms. Unchanged adapters skip evaluation; finalists determine
the actual workload. Training uses one full model per selected GPU and
generation uses data-parallel shards at `0.92` vLLM memory utilization. The
remaining memory is for non-KV overhead; memory reservation is not a guarantee
of 92% compute utilization. CPU codec/restore stages still have little GPU work.

Budget roughly **2–4 days on two RTX 6000 Ada GPUs**, a planning estimate rather
than a measured R37 runtime. Actual duration depends on reasoning lengths,
termination, finalists and kernel throughput. Heartbeats are every 30 minutes;
stage boundaries print immediately. Three GPUs work too. Resume with the same
GPU **count**; physical IDs may change without mixing the sharding contract.

If revision 1 is still running, stop its runner with Ctrl-C and wait for its
owned workers to exit **before pulling**. The new protocol starts separately;
old runs are preserved but cannot be mixed into this comparison.

```bash
cd ~/projects/eai-math-kislay
conda activate eai
git pull --ff-only
unset CUDA_VISIBLE_DEVICES

./scripts/setup_round37.sh
./scripts/run_round37.sh 2,3 data/traces.jsonl
```

Use `1,2,3` instead of `2,3` to start with three GPUs. For an interrupted
**revision-2** run, repeat the same runner command. Outputs are isolated in:

- `checkpoints/r37/revision2/`
- `data/r37/revision2/`
- `.work/r37/revision2/`
- `experiments/rounds/r37_hart_checkpoint/revision2/`

After completion, paste:

```bash
cat experiments/rounds/r37_hart_checkpoint/revision2/final-evidence.txt
```

The collector also writes a machine-local archive, raw failure examples and a
run receipt. The next narrative checkpoint is deferred until a new frontier is
established, not scheduled merely because R37 ends. Reviewed tracked archives must use a different path from
these runtime files to avoid the old `git pull` collisions.
