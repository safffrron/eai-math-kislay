# Post-R41 strategy — build a defensible A/B lead

**Outcome update22 September2026:** this proposal was implemented as R42 and is
now [reviewed](../../experiments/rounds/r42_constraint_codes/ANALYSIS.md).
Eligible B whole-weight515/560 is a main challenger but loses fresh confirmation.
A fixed+constraint ties parent main and regresses on audit; persistent updates
collapse despite real code changes. Do not rerun the exact recipes. See the
analysis for changed-treatment/early-stop proposals and scorer-quality limits.
The following preserves the pre-experiment hypotheses, not current claims.

17 September 2026. **Research proposal, not a built Round42 or a promise of
victory.** Based on exact R41 evidence, mathematical failure excerpts, existing
R1–40 retrospective and a primary-source literature review. The owner now wants
the strongest eligible submissions, not strategic reserves. Existing uploads
remain frozen; previously evaluated models must not be resubmitted contrary to
TA rules.

**Implementation follow-up:** [Round42](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r42_constraint_codes/ROUND.md)
now implements the four-arm A contrast with two rollout waves and three B
controls (adds tile-weight to isolate granularity). B's implemented importance
is diagonal activation-weighted output error, not a constraint-gradient score.
The construction document specifies the actual treatment and limitations;
the proposal below retains its original research motivation. No measured gain.

## What must change

We have not exhausted compression or reached A's accuracy ceiling. We have
repeatedly optimized local reconstruction or teacher-forced prediction under
restricted trainable representations. R41 makes that diagnosis concrete:

- A:23,756,800 trainable centroids, fixed code assignments; approximately22.4%
  lower validation objective, but no clear generation improvement. R40 CE is
  41.43% main/55% audit versus short2500 BF1693.93%/93.5%.
- B:3,416,064 trainable rank2 parameters,1,024 updates,506 hard training IDs
  available. Validation improves24.1% while main loses13/7 answers.
- More completion is not equivalent to more reasoning: most A errors finish,
  and B's new arms lose correct constraint-following solutions despite fewer
  budget failures. See the [failure review](../../experiments/rounds/r41_solution_transfer/FAILURE-REVIEW.md).

This does **not** prove fixed codes are the sole cause or that every local loss
is useless. It does justify stopping default context/rank/loss-weight sweeps.
Do not substitute "more stages" for a materially different treatment.

## Lane 1: nearer-term B submission improvement

**Target a legal x_gdn derivative, not an oversized research winner.** Its
1,796,857,816B package needs at least68,857,816B removed to fit1,728,000,000B.
Aim around1.720GB for margin. Existing lossless packing has already failed to
close this gap; another zip is not a research direction.

Keep x_gdn's GDN matrices intact initially. Its construction grafts the
AutoRound GDN entries onto the R34 representation; Week5 protect-down was
budgeted from a different parent. Recompute actual savings/distortion on
x_gdn rather than copying Week5's downgrade list.

Two proposed treatments, with one immutable Week5 comparison:

1. **Whole-matrix protect-down control:** charge exact container bytes and
   choose calibrated MLP4→3 replacements while delaying down-projection cuts.
   Establish the accuracy cost of meeting the budget on this actual parent.
2. **Finer-grained, behavior-aware allocation:** mix3/4-bit row tiles, charging
   selectors/scales/codecs. Allocate the same savings using training-prefix
   output distortion and verified constraint probes, not weight MSE alone.
   Reuse existing packing concepts where possible; do not build a general
   allocator framework. Include the whole-matrix control to expose whether
   granularity or the importance signal helps.

This is an engineering transfer, not a new mixed-precision algorithm. x_gdn
has only+7 main answers and−0.5pp audit versus Week5, so preserving it may
still not yield a better submission. Stop if actual-byte derivatives lose to
Week5 under matched generation; do not call an illegal parent the B frontier.
If a learned correction is subsequently needed, train inside the final budget,
not on a larger model whose later compression undoes its improvement.

## Lane 2: A needs verified reasoning and movable assignments

### Research hypothesis: constraint-directed quantization learning

The proposed new ingredient is **supervising what a quantized model must not
change while solving**, then allowing its discrete assignments to respond.

Construct fresh, programmatically solvable training families covering number
and symbol binding, legal algebraic transformations, sample-space conditions,
modular constraints and arithmetic. Generate paired valid and single-violation
next steps from independent grammars; symbolic checks establish the labels.
Use matched-length, style-balanced alternatives so superficial fluency cannot
solve the contrast. Differentiate a valid consequence from a fluent change to
the premise. Pair genuinely changed problems with changed solutions—do not
enforce invariance when a number or constraint changes the answer.

The candidate loss is ordinary solution learning plus a margin favouring the
verified next step over its constraint-violating alternative. It is an explicit
logical contrast, unlike R41's token Gram-matrix loss. Mix natural math with
this curriculum and retain correctly solved anchors; procedurally generated
skills alone may not transfer to contest reasoning. Split by template family
as well as random instance, and never make training near-duplicates of the
inspected evaluation questions.

Use student-generated prefixes on training-only problems to expose where the
constraint is lost. A symbolic verifier is authoritative only in its supported
families; elsewhere final-answer verification is weaker and cannot certify a
proof. Do not relabel arbitrary teacher explanations as verified steps.

### Small causal matrix, substantial training

| Arm | Representation updates | Supervision |
|---|---|---|
| A1 | Existing centroids; codes fixed | Ordinary on-policy KD with verified positive-solution anchors |
| A2 | Centroids plus genuine code reassignment | Same baseline |
| A3 | Codes fixed | Baseline plus verified constraint contrast |
| A4 | Codes can change | Baseline plus verified constraint contrast |

All start from R40 CE; use identical data availability, prompt IDs, update
budgets, deployment vocabulary and physical ceiling. Give A1/A2 the same
positive examples as A3/A4 so extra data alone cannot explain the contrast.
Retain frozen R40 CE and hidden8 references. Select on disjoint free-running
generation, not the lowest teacher-forced objective.

For the movable-code arm, use bounded tile/block latent optimization with
CPU-backed persistent optimization state across repeated visits, then re-encode into the same
integer representation. R40's single64-step visit per layer from its decoded
weights was a weak test: about0.012% MLP/GDN code changes by unweighted matrix
means. Do not repeat that exact recipe or assert any nonzero change is useful.
Measure parameter-weighted code changes, actual decoded-weight changes and
generation transfer. Training state is not an inference payload; any retained
residual/codebook/selector is charged. Entropy changes can alter container size
even when code widths stay fixed. No uncharged BF16 shortcut.

This method is a **project hypothesis**, not a demonstrated invention.
Constraint learning, contrastive supervision and discrete QAT each have prior
art. A publication claim would require gains over ordinary QAT and outcome
learning at equal actual bytes, plus ablations and a wider novelty review.

## Known methods we should take seriously, not rename as inventions

- [Reward-Gated OPD](https://arxiv.org/abs/2607.04037) gates teacher KL by
  agreement between verifier feedback and the teacher–student likelihood gap.
  This directly motivates preserving correct student paths that a teacher
  happens to dislike. Its reported setup is Qwen2.5 distillation, not our
  ternary Qwen3.5. Use a faithful baseline before claiming an improved gate.
- [OPRD](https://arxiv.org/abs/2606.06021) supervises representations on
  student rollouts, including multiple layers. Our R41 final-hidden/relational
  losses on source solutions did not test that setting. Multi-layer suffix
  alignment is a fallback if constraint signals fail to transfer; it is not
  automatically a new algorithm or a reason to add another dozen arms now.
- [Reasoning-QAT](https://arxiv.org/abs/2601.14888) supports KD initialization
  followed by reward-based training when a low-bit policy can generate useful
  answers. A now has a viable starting policy, unlike the old all-zero cold
  starts. The paper uses different backbones and2/3-bit settings; its results
  neither certify our10% budget nor establish that we beat published methods.

R31/32 already tried on-policy variants; R33's preference branch had only one
usable training pair; R37 repair had nine hard IDs. These are neither "never
tried" nor convincing exhaustion of correctly populated, current-policy
outcome learning. Before any reward-based arm, measure nontrivial mixed-outcome
groups and teacher/verifier disagreement. If all rollouts in a group fail,
plain within-group reward normalization supplies no useful advantage. Increase
data diversity or use verified repairs rather than silently training an empty
treatment. Do not build a large PPO infrastructure stack for this proposal.

## Consolidation opportunity, not an oracle trick

R40 CE and R41 hidden8 jointly solve301/560 main questions, although each solves
about232. Week5 B and balanced jointly solve522/560. These are correctness-
oracle unions, not reachable single-model scores. Same-parent multi-rollout
controls are necessary to separate model diversity from sampling diversity.

On training-only questions, sample the retained A contenders and keep verified
successful paths, including successes of the smaller model that the teacher
does not prefer. Distill into **one** legal model. No runtime oracle, ensemble,
answer cache or benchmark training. This may improve the curriculum without
new inference dependencies; it is a known consolidation idea, not novelty.

## How we will know whether this is real progress

Allocate roughly two-thirds of experimental GPU time to the A causal matrix
and one-third to B budget recovery, adjusting to measured runtime. No C sweep.
Reserve a fresh, uniformly screened confirmation panel and compare matched
seeds after selection; the R41 audit is now exposed. Include arithmetic and
binding diagnostics, but require improvement on ordinary unseen math, not
merely synthetic probes. Keep completed-wrong, truncated, old-correct-lost and
new-correct-won counts visible.

Keep the exact final-byte limit, offline BF16 restore and official eval.sh
compatibility as essential gates, not a parallel framework project. Week5
A's official0 versus substantial local accuracy remains unresolved. Obtain
TA logs/correct counts and test representative prompts under the official
vLLM stack before interpreting the discrepancy. Local two-prompt integration
success did not validate general accuracy or identify the TA's hidden scores.

**Decision:** pursue a legal B challenger while testing a genuinely different
A learning signal at movable codes. Stop expecting smaller teacher loss,
longer responses, or more experiment names alone to produce a lead. There is
substantial A headroom, but competition outcomes and research gains remain
uncertain. No Round42 build, submission or narrative checkpoint is authorized
by this strategy document alone.
