# Round 37 — full-prefix HART-Q checkpoint

Status: **built; awaiting Pandu execution**  
Band: **Bucket B / 20% resolved-weight ceiling**  
Primary contract: thinking mode, temperature `1`, `max_new_tokens=32768`

## Why this round exists

Rounds 34–36 established a strong physical base but also exposed why nearby
search stopped working. R34 is nearly saturated on MATH-500, while its fresh
RIMO score is much lower and dominated by 32k termination failures. Local
weight/state objectives can improve while free-running reasoning regresses.
Round 33's preference test did not settle late-trajectory learning because it
had only one training pair per pure arm and cropped away the real loop tails.

Round 37 therefore leaves the quantized R34 representation intact and tests a
new causal object: **the distribution and downstream state on windows actually
visited by the compressed model near failure or successful termination**. It
also finally hard-audits the unresolved R36 `x_gdn` artifact.

This is the first executable HART-Q recovery prototype. It is a project
hypothesis, not a claim of published novelty. Its downstream-boundary loss is
a practical LoRA recovery surrogate for one-layer lookahead; it is not claimed
as a faithful reproduction of LAQuant's direct code-QAT equation. A faithful
code-space reproduction remains open if this bridge succeeds.

## Frozen inputs and leakage boundary

- R34 `mlp4_v24k` is the incumbent and adapter base.
- R36 `x_gdn` and the Week-2 R13+JSD representation are controls.
- The BF16 `short2500` checkpoint is the teacher.
- Training problems come only from verified traces after excluding every
  problem found in `data/r27_reset` and `data/r36`.
- `384` problem IDs are frozen before rollout: `320` train and `64`
  validation IDs. Two R34 temperature-one policies produce the student-visited
  trajectories.
- The window builder keeps up to 224 failures, then fills a bounded 320-record
  cache with correct anchors. It preserves the entire prefix and selects a
  1024-token loop, truncated-tail, finished-wrong or successful-terminal
  window. Prefix state is replayed without gradients; only the real late
  window receives gradients.

The post-nomination RIMO and contest sets are evaluation-only. Their outcomes
cannot change training, screening or the nominee.

## Physical candidates

All five arms use exactly the same selected records, BF16 teacher cache,
optimizer schedule and R34 artifact. Rank/scope and objective terms are the
only differences.

| candidate | scope / rank | changed premise |
|---|---|---|
| `kd_all_r8` | MLP+GDN, r8 | matched on-policy teacher-distribution control |
| `lookahead_all_r8` | MLP+GDN, r8 | downstream residual-boundary fidelity plus low-entropy weighting |
| `gdn_state_r16` | GDN, r16 | concentrates capacity on recurrent transitions and a recurrent-readout proxy |
| `hart_gdn_r16` | GDN, r16 | adds hazard weighting, repeated-token unlikelihood and correct-path protection |
| `hart_joint_r8` | MLP+GDN, r8 | complete HART objective across both sequence mixer and reasoning MLP |

The hidden cache samples the residual stream after each group of three GDN
blocks and after its following full-attention block. For the GDN-specific arms,
a pre-hook also matches the recurrent readout entering the last GDN output
projection before each full-attention layer. This is an architecture-specific
state-readout proxy, not the complete internal recurrent matrix. HART weighting
protects confident teacher decisions, emphasizes loop/truncation hazard
positions, penalizes the observed repeated continuation token, and doubles
correct-anchor records as a trust region. The rate term is constant inside each
fixed-rank arm, so it is enforced through exact file-byte validation rather
than pretending to be a differentiable estimate.

Every adapter is charged together with the exact base artifact, vocabulary ID
list, config and adapter files. Anything above `1,863,965,619` bytes is rejected
before generation.

## The ZIP question

Before training, the suite reconstructs the same R34 payload and compares its
current zlib-6 stream with zlib-9, LZMA-6 and LZMA-9. Every candidate must
decode to the same recursive tensor hash. Only a gain of at least 20 MB is
retained and used as the adapter base. The temporary multi-gigabyte streams are
deleted. This can free rate budget but cannot change accuracy.

This is deliberately a generic exact-codec bake-off, not the still-open
semantic-context ANS method.

## Funnel and promotion rule

The runner has 73 crash-resumable stages:

1. preflight, frozen trace snapshot and exact codec bake-off;
2. two 384-problem T1 R34 rollout policies;
3. full-prefix window selection and BF16 teacher cache;
4. five adapters, trained one model per supplied GPU;
5. exact physical validation of five arms and three controls;
6. all eight physical models on n=100 under both neutral-T1 and Qwen-T1;
7. three trained arms plus all controls on n=560 under both policies;
8. R34, `x_gdn` and the one nominee on RIMO-335 and contest-63;
9. paired statistics, failure taxonomy, evidence hashes and bounded cleanup.

The gate promotes the best three trained arms by two-policy mean. The n=560
selector requires worst-policy accuracy within 1.5 points of R34. A model is a
new frontier only if its n=560 two-policy mean is strictly above R34 **and**
its paired net is nonnegative on both hard suites. No proxy loss, codec saving,
or reused-set point estimate can independently promote a model.

## Operations

The process is idempotent and resumes after interruption. GPU IDs may change
on resume, but the GPU count must remain constant because that fixes the
generation sharding contract. Training arms are dispatched across all supplied
GPUs. vLLM uses `0.92` memory utilization per GPU; it is not restricted to the
old 50% setting. Heartbeats occur every 30 minutes.

On two RTX 6000 Ada GPUs this is intentionally a multi-day round. Expect
roughly **45–75 hours**, dominated by about 10,282 possible 32k generations;
actual time depends strongly on early stopping and the number of promoted
models. Three GPUs should shorten the generation and parallel-training phases,
but a resumed run must continue with three GPUs.

```bash
cd ~/projects/eai-math-kislay
git pull
conda activate eai
unset CUDA_VISIBLE_DEVICES

./scripts/setup_round37.sh
./scripts/run_round37.sh 2,3 data/traces.jsonl
```

After completion, paste:

```bash
cat experiments/rounds/r37_hart_checkpoint/final-evidence.txt
```

The collector also writes `archived-summary.json`, `failure-analysis.json`, and
`checkpoint-receipt.json`. After the returned evidence is reviewed, Checkpoint
18 will freeze the result and any promoted artifact; the build does not
pre-write a conclusion.
