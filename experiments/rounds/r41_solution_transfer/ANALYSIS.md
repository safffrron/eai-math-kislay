# Round 41 — completed, no clear new accuracy frontier

Reviewed 17 September 2026 from the supplied terminal log. **91/91 stages,
32.8 hours, six training arms, 53 evaluations, 15,708 responses**,
175,579,555 generated tokens (exact JSON received in the follow-up). No rerun indicated.
All completed restores/optimizer intermediates were cleaned by the runner;
packed models, packages and evidence remain on Pandu.

[Machine-readable terminal record](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r41_solution_transfer/reviewed-terminal-evidence.json) preserves
all printed package sizes, training histories, results, paired flip counts and
reported clustered intervals, with the attachment hash. Counts below are
uniquely inferred from rounded rates at n<=560 and cross-checked against paired
nets. **Exact evidence and failure excerpts have now arrived**: the
[response review](FAILURE-REVIEW.md) confirms all counts and nominees, independently
recomputes question-cluster intervals and inspects concrete mathematical failures.
[Exact evidence](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r41_solution_transfer/reviewed-evidence.json) also records runtime-reported package
hashes; actual weight files were not independently hashed locally. The terminal
archive retains its original, explicitly limited provenance.

## A: genuine deployable contenders, but continuation has plateaued

All eight A packages pass the conservative864MB ceiling with exact roundtrip
reported. The R40 ceiling concern is now resolved at the local packaging level.

| Model | Package bytes | Fresh dev100 | Main560 | Omni200 mean of two seeds | Role |
|---|---:|---:|---:|---:|---|
| R40 solution CE |847,547,333|29%|232/560 =41.43%|55.00%|Default A submission candidate pending official verification |
| R41 hidden8 |847,700,737|36%|231/560 =41.25%|55.75%|Close contender, not established winner |
| R40 hidden KD |847,543,175|35%|207/560 =36.96%|56.50%|Audit-leading alternative with main trade-off |
| R41 CE16 |847,701,088|34%|211/560 =37.68%|54.50%|No improvement over R40 CE |
| R39 long-KD |847,371,971|34%|211/560 =37.68%|51.00%|Week5 submitted model; repack size differs by2B |
| R40 plain diverse KD |847,542,683|35%|—|—|Missing legacy control now evaluated |
| R41 relational8 |847,702,326|34%|—|—|Not nominated: dev tied CE16, lexical tie-break |
| R41 CE8 |847,702,434|29%|—|—|Not nominated |

All current primary scores use the same full-vocabulary TA-style policy, not
the historical masked-policy ranking. Audit seeds share200 questions, not400
independent examples. None of these new packages has an official eval.sh
receipt yet; the old R39 Week5 upload remains frozen at847,371,973B.

Hidden8 versus R40 CE: main loses70/wins69 (net-1); audit nets0/+3, mean+0.75pp,
reported question-bootstrap95% interval **[-4.00,+5.50]pp**. CE16 loses76/wins55
on main (net-21), audit mean-0.50pp with interval[-5.25,+4.25]. R40 hidden's
audit+1.50pp interval[-3.00,+6.25] also crosses zero, while main loses25 net.
There is no defensible new universal A winner from the highest rounded audit
number. R40 CE remains the conservative default; retain hidden8/hiddenKD.

### Missing control changes the causal story

Under the separate legacy masked32768 policy on the exposed R40 DeepMath300:

| Model | Seed4010 | Seed4020 | Mean |
|---|---:|---:|---:|
| R39 parent |69/300|64/300|22.17%|
| R40 plain diverse KD |109/300|111/300|36.67%|
| R40 solution CE |129/300|104/300|38.83%|

Plain fresh-data KD alone recovers **14.5pp**, versus CE's16.67pp improvement
over the parent. CE-minus-plain-KD is +20 answers in one seed but -7 in the
other, just+2.17pp mean; their direct paired interval is unavailable without
IDs. Thus the R40 gain cannot be assigned mainly to the CE term. New data plus
continued codebook adaptation is strongly implicated as a recipe, not isolated
data causality (the frozen parent has no matched extra-step treatment here).
The exposed audit is now diagnostic evidence, not fresh confirmation.

### Why this is not benchmark saturation

The short2500 BF16 teacher scores **526/560=93.93% main and93.50% audit**.
R40 CE leaves **52.50pp main /38.50pp audit** behind. R41 hidden8 finishes about
89% of main prompts but gets41.25% correct; even assigning every truncated
response as a potential rescue cannot explain most of the gap. The main issue
is no longer just emitting EOS: many completed responses are wrong. The received
excerpts now show premise/sign changes, arithmetic errors, lost sample-space
conditions and invented diagram structure. Finished parsed errors account for
272/328 of R40 CE's main failures. See the response review for checked examples.

All A arms reduce the common validation objective by about22.4–22.5%, from
0.55629 to0.43114–0.43186, select the last2048-step checkpoint and visit2048
distinct training questions. Nearly identical surrogate outcomes do not imply
equal generation performance; CE8 has the lowest validation value but only29%
dev. More of this exact validation-loss optimization is not justified as the
default next direction.

The 16k arm has100% complete supervised sequences versus86.77% at8k; average
contexts remain around5k, not16k at every update. Better completion coverage
does not improve main accuracy. The relational arm is **not generation-rejected
on main/audit** because it was never nominated. Its final unweighted relation
loss is0.00708, contributing~0.00071 versus a roughly0.419 CE+KL train term.
That small loss magnitude suggests weak treatment, but gradient norms were not
reported, so it does not prove a negligible gradient or exhaust relational KD.
Fixed assignments and teacher-forced token losses remain substantial research
restrictions; no claim that all low-bit learning strategies are exhausted.

## B: data acquisition fixed; this recovery objective still does not win

| Model | Package bytes | TA20% status | Dev100 | Main560 | Audit mean |
|---|---:|---|---:|---:|---:|
| x_gdn |1,796,857,816|Rejected:68,857,816B over|78%|512/560 =91.43%|89.25%|
| R34 |1,770,638,860|Rejected:42,638,860B over|77%|506/560 =90.36%|88.75%|
| Week5 protect-down |1,709,568,249|Pass|73%|505/560 =90.18%|89.75%|
| R41 balanced |1,721,318,362|Pass|73%|498/560 =88.93%|90.25%|
| R41 uniform |1,721,322,964|Pass|80%|492/560 =87.86%|89.00%|

Week5's frozen original is1,709,568,267B;18B difference in the research repack
does not mean the uploaded checkpoint changed. x_gdn and R34 are **not valid
20% submissions** simply because they were called Bucket B under the old
denominator. Exact lossless coding has now been measured and does not close
their42.6/68.9MB gaps. No dishonest rounding or extra zip assumption is allowed.

Uniform versus Week5 main loses28/wins15 (net-13); balanced loses24/wins17
(net-7). Audit differences are-0.75pp CI[-3.25,+1.75] and+0.50pp
CI[-1.75,+2.75]. Uniform's+7 dev answers do not transfer. Balanced's higher
audit alone does not justify replacing the stronger-main Week5 candidate.
x_gdn main net+7 is also not proof of broad dominance: audit net-2/0 and
CI[-2.75,+1.75] versus Week5. Teacher headroom is4.25pp on audit over Week5,
and3.75pp main; this panel is closer to saturation for B than for A, not
evidence all hidden/harder math is saturated.

Acquisition produced **506 hard train /67 hard validation**, plus1295/180
anchors. The old27-ID shortage is no longer a credible explanation for this
round. Uniform visited286 distinct hard questions; balanced506 (512 hard
updates, six repeats), with1024/1018 total distinct exposures. Both reduce
validation~24.1%, yet lose main accuracy. Both hard and anchor validation
losses improve, so ordinary teacher-forced validation does not detect the
generation regression. This points toward objective/distribution/deployment
mismatch or limited rank2 capacity, not a proven single cause. FP32 factors
are physically charged and exact reconstruction was checked; nevertheless
training's unmerged adapter path and merged BF16 deployment are not the same
computation, so do not claim all possible export sensitivity was eliminated.

## Decisions and next research priority

1. **New user policy: submit the best eligible model, not strategic reserves.**
   No upload is authorized by this analysis alone; previous-week repos stay
   frozen. A default is R40 CE, with R41 hidden8 a close alternative. B default
   stays Week5 protect-down until a genuinely stronger eligible model exists.
   Do not resubmit a previously evaluated model contrary to the TA's rules.
2. R41 evidence/failure JSON is received and reviewed. Still obtain Week5 A's
   TA error/correct-count feedback before interpreting its0 as model accuracy. A full local score
   versus an unexplained external0 is an evaluation question, not an excuse
   to silently alter scores or submitted code.
3. For A, investigate physically charged capacity/code-assignment changes and
   objectives evaluated on model-generated reasoning, with matched controls.
   Another identical extra2048-step fixed-codebook CE sweep is low priority.
   The useful~16.3MB margin is a real design constraint, not free BF16 weights.
4. For B, the near-term submission-oriented target is a **measured budgeted
   x_gdn derivative**: remove~69MB while protecting its generation behavior,
   then compare directly to Week5. Lossless coding alone has failed this size
   test. Broader learning needs generation-aware selection and a changed
   treatment, not only another hard/anchor ratio or more loss-minimizing steps.
5. No Round42 construction or narrative checkpoint in this review. The
   [post-R41 strategy](../../../docs/research/POST-R41-FRONTIER-STRATEGY.md)
   proposes a legal budgeted B challenger and an A movable-code/verified-
   constraint causal matrix. Oracle success unions suggest consolidation worth
   testing, not deployable ensemble scores or an already-invented algorithm.

New evidence removes three uncertainties: legal A packages exist, fresh-data
KD explains much of the R40 lift, and sufficiently populated B recovery still
does not improve this deployment policy. That is useful research progress,
but it is not a new algorithm or new accuracy frontier.
