# Post-Round-36 frontier audit

Date: 3 September 2026

This note answers three separate questions: whether the current search is
saturated, whether the retained model can be called better than published
compression methods, and which changed premises have a realistic chance of
moving the frontier. It is a research plan, not a new result or novelty claim.

## Executive verdict

1. **The current basin is saturated.** Rounds 8–36 have covered scalar
   RTN/GPTQ, mixed precision, vocabulary pruning and prediction, zlib/LZMA and
   order-0 rANS, activation/Fisher allocation, transforms, structured and
   unstructured sparsity, vector/additive/ternary/binary representations,
   low-rank correction, exact-grid QAD, policy distillation, preference
   objectives, official AutoRound and architecture crossover. Another nearby
   group size, seed, rank or local reconstruction loss is local optimization.
2. **The global problem is not saturated.** The repository has not faithfully
   tested reasoning-domain one-layer-lookahead QAT, trace-aligned QAT on a
   sufficiently large late-trajectory population, native Gated-DeltaNet state
   supervision, VQRound, the current full ADMM-Q algorithm, or a
   context-conditioned entropy model. These are changed premises, not more
   tuning of a closed arm.
3. **A universal published-SOTA claim is not defensible.** No public result
   found uses the same Qwen3.5-4B checkpoint, exact physical 20% accounting,
   temperature-one 32k thinking policy and the same math population. Our
   course-leaderboard lead and same-harness results establish the project
   frontier. They do not establish superiority over every published method.
4. **Plain ZIP is already represented.** The retained artifacts already place
   lossless compression over lossy quantization. Zipping the existing `.ptz`
   again should yield almost nothing because that file is already a zlib
   stream. A stronger *probability model* for the quantized symbols can still
   be useful; a second outer archive is not the research opportunity.

## What the retained result does and does not prove

The retained expanded-budget B candidate, `mlp4_v24k`, is physically
1,776,135,539 bytes, or 19.0576% of the 9,319,828,096 bytes in the official HF
BF16 weight files. It scores 507/560 on the deterministic reused suite,
including 475/500 on MATH-500, 19/30 on AIME25 and 13/30 on HMMT February 2025.
It also scores 34/60 at 65k and 149/335 on the post-nomination RIMO population.
Round 35 confirms 261/280 versus R13's 253/280. Round 36 rejects the selected
architecture graft and retains R34.

Those numbers establish a strong project result, but published comparisons are
not apples-to-apples:

| Work | Published setting | Relevant result | Comparison status |
|---|---|---|---|
| Reasoning-QAT | Qwen3-4B, W3G128 | MATH-500 93.47%; BF16 95.33%; its W2G128 model recovers 78.27% from GPTQ's 4.80% | R34's 95.0% MATH-500 is numerically higher, but the model generation, storage format and evaluation protocol differ. This is not a valid win claim. |
| LAQuant | Qwen3-4B, W3/W4G128 | W3 average 58.12 across six reasoning tasks; AIME25 54.69; +15.11 points over ParoQuant on AIME25 | Strong evidence that an untested objective can beat the PTQ basin. It is not an exact Qwen3.5/Bucket-B baseline. |
| ParoQuant | several reasoning LLMs, weight-only low bit | reports +2.4 accuracy points over AWQ on reasoning tasks | Our local Qwen3.5 port scored .886 on the 560-row harness, below R34's .905, which is a valid same-harness result for that port only. |
| Qwen3.5 fixed-grid QAD competition report | exact Qwen3.5-4B, quantized target plus speculative drafter | 6.978x speedup while meeting its competition quality thresholds | Exact architecture, different objective and no comparable math/physical-size result. |
| ExTernD | exact Qwen3.5-4B, about 5.7 effective bpw | WikiText-2 perplexity 10.10 versus BF16 9.78 | A useful C-band representation result, not a matching math result; our bounded transfer failed. |

Sources: [Reasoning-QAT](https://arxiv.org/abs/2601.14888),
[LAQuant](https://arxiv.org/abs/2605.08755),
[ParoQuant](https://arxiv.org/abs/2511.10645),
[Qwen3.5 fixed-grid QAD](https://arxiv.org/abs/2607.04244), and
[ExTernD](https://arxiv.org/abs/2607.13511).

The most accurate wording is therefore:

> We have the strongest measured submission in the course and a retained
> Qwen3.5-4B 20%-checkpoint candidate that is highly competitive on our math
> harness. We have not established a universal published state of the art
> because no matched public evaluation exists.

## Why the old frontier has stopped moving

The repository-level pattern is stronger than any single round:

- local weight, activation, JSD, recurrence and held-out reconstruction losses
  repeatedly improve without improving full autoregressive generation;
- MATH-500 is nearly saturated at 475/500, while the fresh RIMO result is only
  149/335 and most errors terminate at the token cap;
- Round 35 moved more than three billion weight entries through paired-state
  residual fitting and became significantly worse;
- Round 36's selected crossover was slightly better conditional on finishing
  but truncated 181/335 RIMO responses versus R34's 152;
- the TA policy is temperature 1, thinking enabled and 32,768 output tokens,
  whereas much historical selection was deterministic with repetition penalty
  1.20.

This is **objective and horizon saturation**, not mathematical capability
saturation. The current methods mostly optimize a teacher-forced local average;
the hidden objective depends on the free-running trajectory and whether the
model exits a reasoning attractor before 32k.

Recent primary evidence independently reaches the same diagnosis. LAQuant
reports that long-reasoning accuracy tracks K/V-cache fidelity and that a
one-layer lookahead loss outperforms ordinary end-to-end or layer-local
supervision. ReQAT finds that trace alignment changes the value of QAT and that
PTQ degradation becomes more severe in the 24k–32k response range. A separate
failure study identifies loops, budget exhaustion, delayed commitment and
unclosed reasoning segments as characteristic extreme-low-bit pathologies.
See [LAQuant](https://arxiv.org/abs/2605.08755),
[ReQAT](https://arxiv.org/abs/2606.15682), and
[Extreme Low-Bit Inference](https://arxiv.org/abs/2606.02011).

## Lossless compression over lossy compression

Yes, this has been part of the winning representation since Round 13:

- Round 12 measured 101,175,782–101,185,142 bytes of exact zlib savings on the
  then-current integer streams.
- Round 13 streamed the packed W3/W4/W8 representation through zlib and reports
  164,461,394 bytes of lossless saving. The resulting `.ptz` restores the same
  lossy weights bit-for-bit.
- Round 22 used LZMA to make adaptive-codebook artifacts physically legal, but
  those weights scored only .836–.861. Better compression did not repair a bad
  representation.
- Round 29's exact 1 MiB, order-0 tile-rANS stream was 1,025,138 bytes larger
  than the retained whole-file zlib stream. That closes tile-size or coder-only
  sweeps under the same probability model.

`zip artifact.ptz` is therefore double compression. It may save a negligible
header-sized amount or become larger. `zip artifact.pt` is the same broad idea
already implemented by `.ptz`.

There is still one legitimate lossless experiment: keep the exact symbols but
replace the generic byte model with a semantic context model. The contexts
should separate tensor role, layer, projection, code bit-plane, group scale
bin, row/block position and previous symbols, then feed the predicted
distribution to ANS/arithmetic coding. Recent lossless-weight work reports
near-Shannon coding when the model and GEMM tile layout are co-designed, while
EntroLLM similarly combines entropy-shaped quantization with Huffman coding.
See [tile-level ANS](https://arxiv.org/abs/2606.15789) and
[EntroLLM](https://arxiv.org/abs/2505.02380).

This branch must begin with a CPU codec bake-off over the actual R34 streams:

1. zlib levels 6/9, zstd 19/22, LZMA2 and bzip2 as cheap controls;
2. order-0, order-1 and order-2 ANS by semantic stream;
3. bit-plane and residual-to-predicted-code contexts;
4. exact SHA-256 reconstruction, complete table/decoder byte charging and
   measured decode time;
5. stop if the best valid improvement is under 20 MB.

Lossless coding cannot change accuracy directly. Its value is to free physical
bytes that are then spent on causally useful precision. R34 already has 87.83
MB under the stated ceiling, so a codec win should be combined with a planned
precision or correction purchase rather than reported as an accuracy method.

## Highest-probability changed premise: hybrid lookahead QAT

The most credible immediate research method is a faithful LAQuant-style
one-layer-lookahead implementation on the exact Qwen3.5 layout, followed by a
hybrid-specific extension.

Qwen3.5-4B has 32 language layers arranged as eight repeats of three Gated
DeltaNet blocks followed by one full-attention block. Thus 24/32 sequence
mixers carry a fixed recurrent state rather than a conventional growing KV
cache. A Transformer-only interpretation of LAQuant is incomplete for this
model. The official architecture is documented in the
[Qwen3.5-4B model card](https://huggingface.co/Qwen/Qwen3.5-4B).

The implementation should separate three objectives:

1. **Canonical lookahead:** train block `l` so its quantized output, after the
   frozen teacher block `l+1`, matches the two-block teacher output. Use
   reasoning-domain calibration, student-prefix inputs and the exact deployed
   W4 or mixed grid.
2. **Full-attention fidelity:** on the eight attention blocks, directly
   preserve K and V projections plus the next residual stream.
3. **GDN transition fidelity:** on the 24 recurrent blocks, preserve the
   erase/write gates, recurrent state update and block output over suffix
   windows initialized from real long-prefix state. A 32k full backward pass
   is unnecessary: replay the prefix without gradients, detach its state, and
   backpropagate through 512–2,048-token windows around informative positions.

The canonical arm tells us whether the paper transfers. The GDN arm tests a
new architecture-specific premise. They must not be blended before the
canonical control works.

## Project hypothesis: HART-Q

**HART-Q — Hazard-Aware Recurrent Trajectory Quantization** is the strongest
new algorithmic hypothesis produced by this audit. It is not yet a novelty
claim; that requires a working artifact, ablations and a broader prior-art
review.

HART-Q treats compression as a constrained trajectory-control problem rather
than static tensor reconstruction. For a quantized candidate `q`, optimize

```text
L(q) = L_lookahead
     + alpha * L_GDN-state/KV
     + beta  * L_low-entropy-token-margin
     + gamma * L_termination-hazard
     + delta * L_correct-path-trust-region
     + lambda * actual_encoded_bytes(q)
```

where:

- `L_lookahead` is the one-layer downstream residual loss;
- `L_GDN-state/KV` measures the architecture-specific memory trajectory;
- `L_low-entropy-token-margin` protects digits, operators, conclusions and
  other confident decisions whose flip changes a solution branch;
- `L_termination-hazard` penalizes entry into repeated n-gram/state cycles and
  failing to emit a valid answer before 32k, while not rewarding premature EOS;
- `L_correct-path-trust-region` prevents repairs from destroying trajectories
  R34 already solves;
- the rate term uses actual compressed bytes, not nominal bpw.

### Data construction

1. Build a large problem-disjoint math edge pool; freeze at least 20% of IDs
   before any rollout or model selection.
2. Generate multiple exact-TA-policy trajectories from R34 and BF16 at
   temperature 1 with a 32,768-token cap.
3. Verify answers, detect loop onset and align the earliest student/teacher
   reasoning divergence. Keep student-correct/teacher-wrong cases as protected
   negatives against blind teacher imitation.
4. Train on windows around first divergence, late loop onset, answer formation
   and successful termination. Include ordinary correct paths as the trust
   region.

This directly changes Round 33's one-pair/8k-prefix failure and Round 35's
97.7%-correct training population. It also operationalizes the published
measure-locate-restore result, which finds that quantization errors often begin
at an early vulnerable step, using as few as 332 curated examples in its
tested settings. See
[Quantization Meets Reasoning](https://arxiv.org/abs/2505.11574).

### Discrete optimizer and representation

The objective can update standard per-group codes/scales with no runtime
module. Start from R34 or the unresolved `x_gdn` code map, use a straight-
through or vectorized-rounding parameterization, and physically repack each
selected step. Candidate optimizers should be controls, not separate claims:

- VQRound's compact codebook parameterization and all-layer fitting;
- ADMM-Q's constraint schedule, preconditioning and local pair-swap search;
- ordinary STE as the matched baseline.

VQRound explicitly reports Qwen3 support with 0.2% trainable parameters and
128 samples; the August 2026 ReRound paper uses diffusion reconstruction to
resolve midpoint ambiguity, but is less directly aligned with our known
trajectory failure and should be lower priority. See
[VQRound](https://arxiv.org/abs/2602.02151),
[ADMM-Q](https://arxiv.org/abs/2605.11222), and
[ReRound](https://arxiv.org/abs/2608.11045).

## Ranked experimental queue

| Priority | Experiment | Why it is open | Promotion condition |
|---:|---|---|---|
| 0 | Fresh RIMO/contest audit of frozen `x_gdn` | It was 498/560 with 13 fewer truncations than R34 under neutral T1 but never received the frozen hard audit. | Retain only if paired hard evidence is non-negative and termination improves. This resolves evidence; it is not new research. |
| 1 | R34 semantic-context codec bake-off | Plain zlib is proven; semantic probability contexts are not. | Exact round trip and at least 20 MB beyond zlib after all metadata. |
| 2 | Faithful one-layer-lookahead W4 QAT | Closest published method to the observed objective-transfer problem. | Better state/KV fidelity and candidate generation under exact TA policy; no proxy-only promotion. |
| 3 | GDN-state lookahead extension | 24 recurrent blocks make Qwen3.5 materially different from Qwen3. | Positive result over canonical lookahead and R34 on a frozen hard split. |
| 4 | HART-Q hazard/first-divergence objective | Directly targets loops, 32k exhaustion and symbolic branch flips. | Replicated paired gain, reduced truncation without more finished-wrong answers, exact physical fit. |
| 5 | Trace-aligned QAT plus selective entropy minimization | ReQAT shows aligned traces and low-entropy positions matter; prior project QAD did not use a valid late population. | Must beat lookahead alone; otherwise close the extra loss. |
| 6 | Verifier-reward phase after a viable QAT cold start | Reasoning-QAT reports that RL adds value after KD/PTQ initialization. | Only run if priorities 2–5 create a coherent student; never use RL to revive a collapsed representation. |
| 7 | Faithful VQRound and current ADMM-Q controls | Canonical code-space methods remain materially different from our bounded proxies. | They must first beat matched R34 local/state loss, then survive physical generation. |
| 8 | ReRound | Creative midpoint guidance, but expensive and less causally matched to current failures. | One representative matrix and one GDN group must beat VQRound/lookahead before whole-model work. |

## Evaluation contract for the next frontier round

- Primary policy: thinking on, temperature 1, 32,768 maximum new tokens.
- Every candidate/control uses identical prompts, seed schedule and engine
  settings; keep the deterministic single-process lane as a diagnostic only.
- Selection population: a balanced hard development split, not MATH-500 alone.
- Final evidence: untouched problem IDs and paired per-problem statistics.
- Report accuracy, parse, truncation, finished-wrong, accuracy conditional on
  finishing, first-divergence position, loop-onset position, GDN/KV drift and
  actual encoded bytes.
- No promotion from local reconstruction, perplexity, MATH-500 or a reused-set
  point estimate alone.
- Preserve R34, R13 and the C model as immutable controls.

## Decision

Do not spend the next round on more bit allocation, another rank sweep or an
outer ZIP archive. Resolve `x_gdn` and the codec cheaply, then make the main
round a canonical-lookahead versus GDN-lookahead versus HART-Q causal ladder.
That is the shortest route out of the saturated PTQ basin while retaining
falsifiable controls and a physically valid submission path.
