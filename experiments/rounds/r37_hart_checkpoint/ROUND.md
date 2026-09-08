# Round 37 — full-prefix HART-Q checkpoint, revision 2

Status: **complete — replicated x_gdn hard-math gain; no frozen-rule promotion; recovery hypothesis underpowered**

## Final analysis — 9 September 2026

### Decision and evidence provenance

R37 completed 109/109 stages. **Retain both R34 and x_gdn.** R34 remains the
incumbent under the frozen two-policy promotion rule; x_gdn is now a replicated
neutral-T1 hard-math frontier challenger, not a failed method. These are
different conclusions. No submission or narrative checkpoint is made here.

[Reviewed evidence](reviewed-evidence.json) preserves all 53 printed generation
summaries, dataset breakdowns, six training curves and four paired bootstrap
reports, reconstructed from the supplied terminal log at commit `6326339`.
It is deliberately separate from the server's `revision2/archived-summary.json`
to avoid another generated-file pull collision. Integer counts are recovered
from rounded printed rates at known n; raw question-level generations and main
paired flip lists were not supplied. The reported confidence intervals are
copied from the server collector, not independently recomputed locally.

The runner reports 33.3 elapsed hours, already 8.6 at resume: approximately
24.7 hours after the repair, not 33.3 GPU-compute hours. There were 11,976
responses and approximately 164.1 million generated tokens. The 109 stages
include orchestration and skipped branches, not 109 independent experiments.
All six adapters trained and passed physical validation; the fast final progress
jumps reflect the planned funnel, not missing question generations.

### The important result: a real, policy-conditional improvement

| Population / policy | R34 | x_gdn | Difference |
|---|---:|---:|---:|
| Main560 / neutral T1 | 480/560 (85.71%) | 504/560 (90.00%) | +24, +4.29 pp |
| Main560 / Qwen T1 | 520/560 (92.86%) | 510/560 (91.07%) | -10, -1.79 pp |
| Hard-dev100 / neutral T1 | 42/100 | 53/100 | +11 |
| RIMO235 / seed 3706 | 107/235 | 134/235 | +27 |
| RIMO235 / seed 3716 | 108/235 | 124/235 | +16 |
| Contest63 / seed 3707 | 25/63 | 31/63 | +6 |
| Contest63 / seed 3717 | 24/63 | 28/63 | +4 |

Mean RIMO accuracy across seeds rises **45.74% -> 54.89%**, +9.15 pp;
the question-clustered 95% interval for the gain is **[+4.68, +13.62] pp**.
Contest rises **38.89% -> 46.83%**, +7.94 pp, interval **[+2.38, +14.29] pp**.
Both seeds agree in direction on both populations. These are 235 and 63 unique
questions, not 470 and 126 independent questions. Both populations were exposed
before R37; intervals condition on the two fixed seeds and do not establish
unseen generalization or a new algorithm's novelty. Do not pool hard-dev100
with the audits as independent confirmation.

Against the actual Week-2 B control in this run, x_gdn also improves both main
policies: neutral **504 vs 482/560** (+22), Qwen **510 vs 498/560** (+12).
Main paired flip counts were not printed, so these are observed count gains,
not new significance claims. R34 itself is 480 vs Week-2 482 under neutral
sampling here: historical deterministic improvements cannot be assumed to
hold for every stochastic policy. Week-2 received hard-dev (38/100) but not the
post-nomination hard audits; no direct hard-audit Week-2 comparison is claimed.

`x_gdn` is the already-built R36 architecture crossover: use AutoRound-200
entries for eligible GDN matrices and retain the R34 entries elsewhere
(`frontier36.fixed_choice`). It is not an R37 HART-trained model, a dense BF16
GDN escape hatch, or a newly invented quantizer. The setup reports an artifact
of 1,802,225,536 bytes (19.3375% of the resolved HF weight denominator),
26,089,997 bytes larger than R34. This fits the adopted B ceiling but is not an
equal-byte-budget proof of a superior algorithm. Its complete physical manifest
and hashes remain on Pandu; the pasted setup gives artifact bytes.

### Why the collector says false

`156_select_round37.py::nominate` requires each main policy to be no more than
1.5 percentage points below its matched R34 baseline. Qwen R34 scored 520/560,
so an eligible challenger needed at least 512/560. x_gdn scored 510: **two
answers short**, despite +24 neutral-main and the strongest hard-dev result.
The eligible nominee was gdn_state_r16. It then lost 23 and 12 RIMO answers.
The final boolean is about this frozen nominee/rule, not every retained model.
This is a selection-objective limitation, not a runtime error. Preserve the
negative predeclared decision; record x_gdn separately rather than moving the
threshold after seeing its audits. The hard x_gdn comparison itself was planned
unconditionally, so it is not a newly cherry-picked evaluation request.

For future rounds, define a primary deployment policy and maintain a measured
policy trade-off frontier instead of a single all-policy veto. The TA has only
confirmed temperature=1, thinking and 32k, not top-p/top-k/penalties; our neutral
policy remains a proxy, not a fully verified reproduction of their evaluation.

### What changed in the failures

RIMO truncations across two seeds fall **207/470 -> 114/470** (44.04% ->
24.26%, 44.9% relative reduction); mean tokens fall 27,342 -> 23,864 (~12.7%).
Contest truncations fall 72/126 -> 57/126 (57.14% -> 45.24%). This is consistent
with better termination, not merely answering the same number of questions
faster. It does not prove that each avoided truncation became a correct answer.
Indeed x_gdn's RIMO finished-only accuracy is lower: .749/.695 versus
R34 .862/.764. Completing additional difficult questions can lower that
conditional metric while raising total accuracy; compare overall accuracy first.

The secondary Qwen-policy regression is real: x_gdn has fewer truncations
(17 vs 25) yet ten fewer correct answers. It loses 2 MATH, 2 AIME25 and 6 HMMT25
answers. Better termination is not sufficient for mathematical correctness.
Under neutral T1 it gains 20 MATH and 6 HMMT25 but loses 2 AIME25. Thus this is
not uniform improvement on every math subdomain. Main paired significance and
problem-level lost/gained mechanisms cannot be established from aggregates.

### Why the recovery ladder did not deliver

The intended hard-failure training distribution never materialized. R34 solves
376/384 neutral rollouts and 377/384 Qwen rollouts. Selected training has only
**9 loop windows from 9 unique failures, against 247 correct anchors** (96.48%
anchors). Validation has 6 loops from 4 failed IDs and 58 anchors. Across both
splits: 305 anchors, 15 loops, no selected finished-wrong or non-loop truncated
windows. Long verified traces were not a substitute for challenging problems.
The warning correctly says hazard population inadequate, but merely printing
it did not fix the experimental design. A six-arm objective ablation on nine
failure examples is predominantly anchor distillation, not a strong test of
failure recovery. Selection excludes known evaluation IDs but does not prove
these trace problems were unseen in older source-model training.

| Recovery arm | Selected step | Validation improvement (own loss) | Hard-dev correct /100 | Neutral / Qwen main correct /560 |
|---|---:|---:|---:|---:|
| kd_all_r8 | 32 | ~1.50% | 33 | not advanced |
| lookahead_all_r8 | 28 | ~1.74% | 37 | not advanced |
| gdn_kd_r16 | 28 | ~1.72% | 40 | 485 / 513 |
| gdn_state_r16 | 21 | ~1.45% | 42 | 481 / 514 |
| hart_gdn_r16 | 28 | ~0.24% | 39 | 491 / 514 |
| hart_joint_r8 | 32 | ~0.33% | 37 | not advanced |

No learned arm beats R34 on hard-dev100. The state nominee falls to
180/470 RIMO responses correct versus 215/470; mean delta -7.45 pp, reported
interval [-12.13, -3.19] pp. Truncations increase 207 -> 247. Contest is 47/126
versus 49/126, with an interval spanning zero. Other trained finalists did not
receive these hard audits; do not invent their hard-test scores or claim they
were all statistically rejected there.

All selected adapters survive BF16 merge: ~15.6% of targeted coordinates
change, and merged validation still improves. That rules out a completely
rounded-away/no-op update as the explanation; coordinate counts do not measure
useful capacity or prove a large functional change. The readout-specific signal
barely moves: gdn_state's selected-step readout loss .012966 is slightly higher
than its step-7 .012959. Most selected total-loss reduction comes from KD.
HART loop validation stays around .815-.816. Larger numerically different
losses must not be compared across objective definitions as if they shared a
scale. There is no meaningful evidence here that the intended loop-repair
mechanism was learned. More steps alone are not justified by these curves.

The initial full-model replay audit passed after the repair and all six workers
completed. Individual teacher/student prefix modes and complete training reports
are not printed here; do not claim every worker used full-sequence gradients
without reading those reports. The small setup smoke is not experiment evidence.

### Codec and research decisions

LZMA9 saves 3,983,791 bytes over the 1,776,135,539-byte retained stream (~0.224%).
It correctly fails the 20 MB promotion threshold. Stop generic outer-codec
sweeps on this representation; lossless coding cannot itself raise accuracy.

- **B:** use x_gdn as a serious next-round hard-math reference alongside R34.
  Freeze the two artifacts, then confirm the policy trade-off on a newly sealed
  math set. That is targeted confirmation, not another allocation sweep.
- **Recovery:** do not repeat these six recipes on the same 384 problems.
  Mine a substantially larger, diverse non-evaluation failure pool; generate
  verifier-correct continuations from failed prefixes before investing in more
  objective variants. Correct source traces alone did not supply such a pool.
- **A:** R37 tested no 10% model. It says nothing new about A feasibility.
  The next substantial research lane remains gradual compression with learned
  representations and protected recurrent dynamics, not another abrupt binary
  collapse followed by tiny recovery. Budget the physical codebooks/corrections.
- **Novelty:** architecture-specific quantizer crossover has useful empirical
  support, but no new-algorithm claim follows from it. HART remains unproven.
  No checkpoint or submission is automatically created from this mixed result.

Optional next evidence, requiring no GPU rerun: the server's
`revision2/failure-analysis.json`, `revision2/archived-summary.json` and
`teacher-cache/complete.json` would let us inspect actual errors, main paired
flips and replay modes rather than infer them from aggregate termination rates.

---

## Original construction record (historical)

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
