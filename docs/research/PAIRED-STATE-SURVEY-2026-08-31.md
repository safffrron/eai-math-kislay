# Round-35 research — from local fitting to paired trajectory correction

Reviewed 31 August 2026. This is a design review, not experimental evidence.
Implementation: [Round 35](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r35_paired_state_frontier/ROUND.md).

## Global diagnosis

We have not exhausted compression research. We exhausted many **bounded local
ports**: scalar/VQ cold starts at A, low-rank sharing, representative transforms,
simple sparse formats, fixed-grid projection, and small offline/on-policy
adapter losses. Those negative results remain valuable but do not invalidate
the original papers at their full scale or under different representations.

R33 fixed a major measurement problem and uncovered an invalid one-training-pair
preference test. R34 then found a real candidate by changing the allowed byte
budget and broad MLP capacity, not by inventing a quantizer. It gained 14/560
answers but changed vocabulary/embedding precision simultaneously. Its
checkpoint is extensively reused; the high is provisional.

Three independent obligations follow: attribute the capacity gain, compare a
faithful untried canonical quantizer, and test a changed residual-learning
premise with actual long-context states. R35 does all three and adds a sealed,
project-disjoint confirmation subset. It does not make the next decision from
local MSE alone.

## Primary sources and implementation decisions

### AutoRound / SignRoundV2 — canonical comparator, not our invention

Official AutoRound performs block reconstruction by tuning rounding and scale
parameters. SignRoundV2 extends the algorithm and its quantization-format
support. This is different from our fixed-grid nearest projection and small
STE adapters. The repository already declared an optional dependency, but the
experiment lookup found no completed canonical AutoRound trial.

Use the official **0.14.2 wheel**, SHA256
`4265c11d33a6f688c211bfed87e4698b685473efe1d6faf95d744a3f7c19ca24`, not moving
GitHub main or a package upgrade of the verified core. Compare optimized RTN
and 200 learned iterations with identical train data and target modules.
Export its actual codes/scales into the existing physical format, testing exact
BF16 reconstruction. The official full-range implementation permits signed
scales; a real local library smoke test exposed this and the capture supports it.
The same smoke test covers Qwen's native text-only calibration view and repairs
mask plumbing across recurrent/full-attention blocks without changing the
optimizer. Both optimized RTN and learned iterations are exercised.
Sources: [official implementation](https://github.com/intel/auto-round),
[SignRoundV2](https://arxiv.org/abs/2512.04746),
[official workflow](https://github.com/intel/auto-round/blob/main/docs/step_by_step.md).

### EoRA — the local compensation control

EoRA weights a compression residual using the activation eigenspace before
low-rank approximation. Plain unweighted SVD need not preserve important output
directions. That motivates an input-weighted local correction rather than
comparing a new trajectory method against an artificially weak rank control.

R35 solves reduced-rank ridge regression on the sampled local residual,
`X_student (W_teacher-W_student)^T`. It is **EoRA-motivated**, not an exact
reproduction: sample-space damping, bounded randomized SVD and held-out BF16
merge-strength selection differ from the paper's full construction. The same
solver/capacity is shared with the new paired arms.
Sources: [paper and algorithm](https://arxiv.org/abs/2410.21271),
[NVIDIA implementation](https://github.com/NVlabs/EoRA).

### GPTAQ / ResComp — accumulated error is a distinct target

ResComp revisits compensation-based quantization when teacher and compressed
upstream inputs differ. Its derivation distinguishes input error from the
error introduced by previous weight compensation and maintains alignment to
the original floating-point output. This makes it incorrect to assume every
useful repair is captured by local weight residuals.

R35 borrows the **paired original-output target**, not ResComp's column-wise
quantization update or its reported accuracy. It fits a small side residual to
`X_teacher W_teacher^T - X_student W_student^T` on aligned trajectories, leaving
the exact R34 bitstream intact. Simultaneously applying all local corrections
can still overcorrect downstream states; the explicit local, paired, tail and
guard arms plus held-out strengths test this risk.
Source: [ResComp, April 2026](https://arxiv.org/abs/2604.07955).

### VQRound — open, deferred, not dismissed by earlier VQ cold starts

VQRound encodes learnable rounding offsets with compact vector-quantized
parameters. This differs from our destructive low-bit weight-codebook cold
starts. Faithful use requires its parameterization and distillation workflow,
not relabeling an old scalar rounding probe. It remains a later canonical
candidate; R35 first establishes whether the official learned-rounding family
can beat the stronger R34 body under exact export.
Sources: [VQRound](https://arxiv.org/abs/2602.02151),
[official implementation](https://github.com/zhoustan/VQRound).

### ReRound — very recent, but not a free pretrained quantizer

The August 2026 paper proposes conditional diffusion for calibration-free
rounding. Its reported small-model experiments do not establish superiority
over this project's calibrated GPTQ Qwen3.5 representation. The learned prior,
training distribution and export path would be substantive new implementation
work. Do not substitute random noise around rounding thresholds and call it
ReRound. Kept open pending a faithful executable prior and matched comparison.
Source: [ReRound, August 2026](https://arxiv.org/abs/2608.11045).

### Rotation, data scale and behavioral training remain open

Influence-adaptive Walsh–Hadamard quantization combines rotation and feature
rescaling before quantization. Some rotation/gauge concepts were already tested
here in R12, so absence of a named SpinQuant/QuaRot lookup hit is not proof of
a new premise. A later port needs exact hybrid-GDN invariance and a physical
side-information budget. [Influence-adaptive Walsh–Hadamard](https://arxiv.org/abs/2605.25203).

RecoverLoRA studies low-bit recovery with substantially different targeting and
data scale from our hundreds-of-traces experiments. R35's 384 deterministic
rollouts do **not** test a large stochastic verifier-scored preference pool.
Corrected DPO/SimPO/OXA, selective recovery, and trajectory fusion therefore
remain open. They are not marked exhausted just because the next round chooses
a different, more bounded mechanism. [RecoverLoRA](https://arxiv.org/abs/2606.04238),
[TrajFusion](https://arxiv.org/abs/2602.04391).

## Cross-domain hypothesis: protected paired-state residual regression

This combines ideas from system identification, reduced-rank regression and
control-system disturbance compensation. The **project hypothesis** is to spend
limited correction rank on discrepancies observed in compressed-model states,
particularly near late reasoning/termination, while assigning zero correction
targets to trajectories the compressed model already solves correctly.

For a body linear and trajectory-position pair:

`X = compressed-model inputs`

`T = teacher outputs on teacher inputs - compressed outputs on compressed inputs`

Fit rank-16 `D = BA` to minimize

`||sqrt(w) (X D^T - T)||² + lambda ||D||²`.

The final-position arm uses weight 4 at the actual response tail. The guard
arm additionally sets `T=0` on correct student rollout states and multiplies
their weight by 4. Neither terminal correctness nor late weighting guarantees
that this local linear target repairs reasoning; incorrect but stable reasoning
may need a behavioral objective instead. That is a falsifiable limitation,
not something to hide if proxy loss improves without generation gains.

Important distinctions from past work:

- R18–20: side adapters are a reused representation, but sparse logit JSD is
  not this paired linear-state regression target.
- R25–28: fixed-grid code tuning had zero selected motion; R35 stores a
  separately charged continuous correction and audits actual BF16 movement.
- R31 response-hidden alignment: student-visited **short prefixes** and
  gradient-trained hidden losses differ from full-context paired linears,
  closed-form regression, shared IDs and protected correct trajectories.
- R33: does not repeat its invalid one-pair preference split. Uses 320/64
  shared problem IDs; reports actual failure counts and marks insufficient
  failures as underpowered rather than “method exhausted”.

## What would count as novelty or success?

The vocabulary controls, AutoRound, regression solver, LoRA storage and
activation-weighted compensation are **not novel algorithms**. The protected
paired-state/true-tail construction is a research combination we have not
tested before; it is not yet established as original in the literature.

To claim more than a new combination, it must beat the local and ordinary
paired controls at comparable physical capacity, preserve gains on the frozen
confirmation set, and explain which failure classes changed. Then perform a
targeted novelty review against asymmetric reconstruction, EoRA variants,
trust-region distillation, outcome anchoring and system-identification repair.
A positive n=560 maximum alone is neither novelty nor proof of generalization.

The independent confirmation source is the pinned MATH test mirror, excluding
all available project train/snapshot overlaps. Its provenance is auditable;
its absence from Qwen pretraining is not knowable here.
[MATH dataset mirror](https://huggingface.co/datasets/EleutherAI/hendrycks_math).
