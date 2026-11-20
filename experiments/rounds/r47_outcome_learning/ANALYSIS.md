# Round47 review — learning signal improved, deployed models did not

Reviewed26October2026 from the supplied evidence, final text and failure samples.
Exact input hashes: [review-inputs.json](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r47_outcome_learning/review-inputs.json). The complete compact
collector result is [reviewed-evidence.json](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r47_outcome_learning/reviewed-evidence.json); raw runtime
paths are deliberately not tracked. No submission or checkpoint promotion.

## Decision

**No broad frontier gain. Keep B tile and C uniform6 as default controls.**
B matched CE remains a contest alternative; C witness-JSD remains a useful
contender. Reject promotion of all four final R47 treatments. Preserve their
evidence and learned parameters; this result closes these recipes, not RL or
full-parameter learning as entire fields. A was not tested and is unchanged.

| Candidate | Main /560 | GSM /400 | Contest /126 | Fresh /256 |
|---|---:|---:|---:|---:|
| B tile parent |508 (90.71%)|342 (85.50%)|68 (53.97%)|239 (93.36%)|
| B R46 matched CE |506 (90.36%)|336 (84.00%)|76 (60.32%)|240 (93.75%)|
| B R47 CE wave3 |442 (78.93%)|300 (75.00%)|66 (52.38%)|219 (85.55%)|
| B R47 RL wave3 |500 (89.29%)|326 (81.50%)|70 (55.56%)|230 (89.84%)|
| C uniform6 parent |525 (93.75%)|372 (93.00%)|78 (61.90%)|248 (96.88%)|
| C R18 tail |522 (93.21%)|371 (92.75%)|74 (58.73%)|248 (96.88%)|
| C R45 witness-JSD |523 (93.39%)|374 (93.50%)|77 (61.11%)|249 (97.27%)|
| C R47 CE wave3 |465 (83.04%)|278 (69.50%)|66 (52.38%)|195 (76.17%)|
| C R47 RL wave3 |508 (90.71%)|350 (87.50%)|73 (57.94%)|239 (93.36%)|

All share full-vocabulary BF16 thinking evaluation: T1,p.95,k20,pp1.5,rp1,
32,000 output tokens **per question**, seed4510; contest also seed4520.
Contest126 means two attempts on63questions, not126independent questions.
GSM400 comprises50related families. Main/dev are heavily exposed; fresh256
was withheld before this round, but is now exposed and must not be reused as
an unseen final panel. It is official TRAIN material, not pretraining-clean.

## The result is not a packaging failure or a marginal tie

14,190 evaluation responses are represented, including5,430 reused responses
and8,760 newly generated responses. All12 exports pass physical size checks
and change actual BF16 weights. Final B artifacts are about1.721GB; C about
3.162GB. Nominal bit widths are not being mistaken for physical eligibility.

Paired wins/losses against each unchanged parent:

| Treatment | Main | GSM | Fresh |
|---|---:|---:|---:|
| B CE |15 /81|20 /62|4 /24|
| B RL |15 /23|18 /34|2 /11|
| C CE |6 /66|12 /106|1 /54|
| C RL |9 /26|12 /34|2 /11|

B RL's contest increase is only2responses over126. The question-clustered
bootstrap interval for its accuracy difference is approximately
−4.76 to+7.94percentage points. No contest breakthrough is established.
C CE's contest difference is−9.52points, interval−15.87 to−3.17.
Per-panel exact paired p-values are archived, but are descriptive: no
multiplicity adjustment, and GSM individual-question tests ignore families.

RL versus CE gains58main/26GSM/11fresh answers in B and43/72/44 in C. This
supports outcome learning **relative to this harmful imitation control**,
not relative to the retained frontier. RL sees four trajectories plus a .1CE
term while CE sees one canonical solution; this is not a token/compute-matched
isolation of the RL objective.

## What happened inside training

The run generated18,432 rollout attempts and63,133,927 rollout tokens. Yet
the selected mixed-outcome complete groups were only:

| Band | Wave1 | Wave2 | Wave3 | Total | Selected /2304 pool questions |
|---|---:|---:|---:|---:|---:|
| B |91|115|104|310|13.45%|
| C |33|46|46|125|5.43%|

The planned256groups/wave was a cap, not the achieved training population.
C rollout correctness was91.2–93.0%; B85.6–87.4%. Most groups were all-correct,
all-wrong or incomplete and were discarded. C's expensive sampling therefore
fed only125 optimizer updates, on a narrow hard subset. Training scored
41,259canonical positions in B CE and17,939 in C CE, versus357,296/145,867 total
scored positions in their RL counterparts. These are scored positions, not all
forward context tokens and not equal quantities of unique supervision.

The code retains rank2 B/rank16 C residuals over a frozen compressed parent.
It does **not** train the full4B model. AdamW state persists between waves, with
a restarted per-wave1e−5→1e−6 schedule. The RL objective is clipped token-mean
RLOO, .02sampled squared-log-ratio trust and .1canonical CE; it is neither
full-distribution KL nor a DAPO reproduction. C selects on its RL policy even
for later CE waves, so later CE's population is not sampled on-policy by CE.

First-update mean absolute log-ratio discrepancies are .009–.014, below the
gross mismatch guard. Final-wave last16 clip fractions are only.012B/.013C.
That is not evidence that the model stayed behaviorally unchanged: the trust
term observes a small token subset of selected trajectories, not successful
reasoning across the whole distribution. B RL has one pre-clipping gradient
norm18.90; gradients are clipped to1. C CE's observed maxima are about5 while
RL's are below.74. No NaN/exploding-loss failure is shown.

Dev CE degrades across waves: B .801→.778→.722 and C .852→.761→.773. C's
training CE decreases while generalization deteriorates. Final exports were
predeclared; they were not chosen by the newly reserved panel. The early
dev deterioration should stop us from repeating this schedule unchanged.

## Shorter is not smarter

Main mean tokens: B6312→4563CE/5291RL; C5669→3408CE/4338RL.
GSM C falls from2413 to719CE/1588RL while accuracy falls93.0→69.5/87.5%.
Fresh C falls2413→1176CE/1745RL, with53/9 fewer correct answers.
Contest truncations decrease sharply, but most rescued completions are wrong.
These results reject token efficiency or finishing rate as substitutes for
accuracy. Training used unfiltered softmax and≤15,360 output tokens, while
evaluation uses the frozen penalties/top-p/top-k and32k. That distribution
gap is a limitation, not proof it caused the loss.

## Failure inspection and global diagnosis

See [FAILURE-REVIEW.md](FAILURE-REVIEW.md) for independently checked examples.
Some losses are elementary: missing a365days conversion, omitting dimes or
one person's quantities, abandoning the divisor formula, and final answers
contradicting the worked text. These are not all hard-contest capacity limits.
One apparent main win is only a checker representation issue: `-I` versus an
explicit negative identity matrix. We retain original scores and annotate it;
we do not retrospectively repair labels just for favorable candidates.

The broadest supported conclusion is **narrow adaptation damages retained
reasoning/semantic reliability**. Short canonical targets, failure-conditioned
selection without a broad all-correct preservation population, small residual
capacity, and sparse trust constraints are plausible contributors, not proven
individual causes. Earlier rounds also contain strong source/representation
gaps. Neither this run nor the near97% easy fresh score proves benchmark
saturation: C still solves only78/126 contest attempts and B68/126.

## Changed premise for R48

1. Stop making another residual-learning sweep the centerpiece. Compare real
   upstream compressors with identical size accounting and native hybrid scope.
2. Implement actual QTIP full-Hessian LDLQ/3INST trellis, including an A
   MLP1/GDN2/attention2 layout. The prior lattice proxy did not test this.
3. Measure pinned author Qwen3.5 QUASAR and Nota QAD models with attribution,
   offline BF16 export and text-only byte accounting. Recompress QUASAR for
   A/B to test whether compression-adapted source weights transfer.
4. Give C higher-bit options, and B a GDN-protection contrast, rather than
   assuming an all-W4 C baseline spends the whole40% allowance.
5. Longer-context GPTQ/GPTAQ and QTIP state-width comparisons supply depth.
   A new reserved confirmation set tests the predeclared nominees. No guarantee
   of improvement, no claim that every published algorithm has been exhausted.
