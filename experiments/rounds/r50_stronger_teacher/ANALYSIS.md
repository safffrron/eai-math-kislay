# Round 50 analysis — 8 November 2026

**Complete, reviewed, no promotion.** All eight trajectories trained and all
16 exports passed the reported physical-size/round-trip checks. Every trained
trajectory was substantially worse than its own starting model. This is a
negative result for this particular distillation recipe, not evidence that
stronger-teacher distillation or long-context learning cannot work.

Sources: [full evidence](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r50_stronger_teacher/reviewed-evidence.json), [derived metrics](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r50_stronger_teacher/reviewed-metrics.json),
[collector output](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r50_stronger_teacher/reviewed-final-evidence.txt), [input hashes](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r50_stronger_teacher/review-inputs.json),
and [mathematical failure review](FAILURE-REVIEW.md). The importer checks all
89 measured panels, 16 build reports, contiguous optimizer histories, paired
flip count identities and the 691 supplied failure excerpts. Those excerpts
are at most eight wrong responses per panel, **not a random failure census**.
The full checkpoint bytes and full raw generations remain on Pandu; their
reported hashes/round-trip flags were not independently rerun on this host.

## 1. What actually won?

Nothing trained in R50 replaces a retained model. Counts below retain the
original checker labels. Contest pools two seeds on the **same 63 mixed
AIME/HMMT questions**; it is not 126 independent questions or pure HMMT.
Fresh256 is a new MATH panel, different from R49's fresh1024. A dash means
unmeasured. Main/GSM/contest controls reuse matching R49 evidence where the
protocol permits; this is not a fresh independent replication of every control.

| Candidate | Main /560 | GSM /400 | Contest /126 | Fresh /256 |
|---|---:|---:|---:|---:|
| A retained R44 offline-JSD p2 | 243 | 143 | 3 | 87 |
| A canonical, step128 | 44 | 23 | 0 | — |
| A teacher30k, step128 | 77 | 21 | 0 | 26 |
| B retained R49 QTIP out4 | 511 | 377 | 76 | 242 |
| B retained QTIP | 516 | 370 | 69 | 234 |
| B canonical, step384 | 143 | 160 | 0 | — |
| B teacher8k, step384 | 199 | 148 | 14 | 54 |
| B teacher30k, step384 | 180 | 140 | 8 | 49 |
| C retained HQQ6/embed4 | 527 | 372 | 77 | 241 |
| C retained uniform6 | 515 | 376 | 82 | 241 |
| C retained QTIP | 521 | 383 | 78 | 246 |
| C canonical, step384 | 174 | 178 | 1 | — |
| C teacher30k, step384 | 177 | 162 | 7 | 52 |
| C uniform teacher30k, step384 | 189 | 165 | 7 | 47 |

For scale: B falls from **91.25% to 35.54%** main accuracy in its better
teacher arm, and **94.53% to 21.09%** on fresh. A falls from 43.39% to
13.75% on main. C HQQ falls from 94.11% to 31.61%. No confidence-interval
debate is needed to decide against these replacements.

The retained controls remain complementary: B QTIP leads main, out4 leads
GSM/contest/fresh; C HQQ leads main, uniform6 leads contest, QTIP leads
GSM/fresh. The new C-QTIP fresh score is a **measurement of an existing
model**, not a new compression algorithm. Pairwise raw correctness maps among
these controls were not supplied; small control differences are not certified
statistically significant wins. None of the R50 treatments was submitted.

### Paired confirmation makes the regression unambiguous

| New model, versus its own parent | Previously correct, now wrong | Previously wrong, now correct | Net fresh change |
|---|---:|---:|---:|
| A teacher30k | 66 | 5 | -61 |
| B teacher8k | 188 | 0 | -188 |
| B teacher30k | 193 | 0 | -193 |
| C teacher30k | 190 | 1 | -189 |
| C uniform teacher30k | 194 | 0 | -194 |

This is not just an unfavorable mix of questions. Almost every change is a
loss of a previously solved problem. The selector chose the least-bad learned
checkpoint, not one that improved on the parent. Already on dev64, A's
parent had28 correct versus teacher11/10 at128/384; B's parent60 versus
teacher8k14/22 and teacher30k15/16; C's parent61 versus teacher15/22.
Generation testing started too late to observe the onset of damage: step128
already represents512 example exposures.

## 2. The proposed larger teacher was not stronger on our diagnostic

At the matching contest seed, the actual adapted short2500 4B source scored
**43/63 (68.25%)**, versus **34/63 (53.97%)** for Qwen3.5-9B. Both scored
61/64 on development. This is one small, exposed contest slice, not proof
that9B is universally worse. It nevertheless invalidates the assumption that
parameter count alone made this teacher superior for our current task.

Teacher generation accepted984 of1,024 questions (96.09%):737 MATH and247
GSM, with40 rejected. Two draws were allowed; selection retained the first
completed answer-matching draw, not the shortest. A correct final answer does
not certify every intermediate step. High acceptance on this easier training
pool does not establish superiority on HMMT-level reasoning.

The pool contains8,476,424 student-tokenized sequence tokens. Of984 sequences,
421 exceed8,192 tokens,146 exceed16,384, and31 exceed24,576. The maximum is
29,949. These lengths include prompt/termination tokens, not just answers.
The accepted teacher text itself was not attached, so this review cannot
certify its entire reasoning quality or semantic deduplication.

## 3. We really used long context, but very sparse direct supervision

There was **no hidden 6–7k hard cap** on the30k arms. Across384 updates:

- 10,140,749 input-prefix tokens were processed, averaging6,602 per example
  exposure. Short canonical anchors and variable-length demonstrations lower
  this average; it is not the maximum length.
- 309 updates included a prefix over8k,136 over16k, and34 over24k.
- The maximum observed training prefix was29,949 tokens.
- Only64 prediction positions per example were directly supervised. With
  accumulation4 this gives **at most98,304 direct labels** for the entire
  trajectory, under0.97% of the number of processed prefix positions.

Unselected context tokens can still receive gradient through attention and
recurrence. “Under1%” describes direct next-token labels, **not** a claim
that99% of the model's computation receives no gradient. Actual sampled-label
counts were not logged; the figure is an upper bound.

Half the positions are sampled in the last quarter, and the other half from
the remaining completion positions. For long sequences this puts roughly
62.5% of labels in the last quarter, about five times the per-token sampling
weight of the earlier three quarters. This emphasizes endings without fully
teaching the reasoning trajectory that should lead there.

The schedule has1,536 example exposures over984 distinct questions, about
1.56 passes, with552 repeated exposures. Teacher arms have1,152 teacher and
384 canonical exposures. Canonical sequences average only397 tokens and max
2,767. They are official short solutions wrapped as thinking text, not a
sample of the parent's successful long reasoning policy.

There is also a design detail worth retaining: anchor selection is
`micro != 0`, with a fixed shuffled order. Because984 is divisible by4,
246 questions always occupy canonical positions and738 always occupy teacher
positions on repeated passes. The arms share the same question ordering, but
**each teacher-arm question does not receive both target styles**.

B8k beats B30k on every reported selected-checkpoint panel, including
14 versus8 contest answers and54 versus49 fresh answers. Both are very bad
relative to the parent. This does not establish that longer context is
intrinsically harmful; it rejects “longer prefixes alone will fix this recipe.”

## 4. Loss went down while generation got worse

| Trajectory | Mean train CE, first16 → last16 updates | Updates clipped /384 | Peak allocated CUDA GiB |
|---|---:|---:|---:|
| B canonical | .892 → .493 | 154 | 16.34 |
| B teacher8k | .554 → .447 | 71 | 18.16 |
| B teacher30k | .536 → .432 | 65 | 26.08 |
| C canonical | .796 → .478 | 229 | 16.79 |
| C teacher30k | .513 → .421 | 197 | 26.54 |
| C uniform teacher30k | .503 → .418 | 159 | 26.54 |
| A canonical | 1.182 → .646 | 384 | 13.85 |
| A teacher30k | .882 → .666 | 384 | 23.44 |

First/last windows contain **different examples**; this is not a fixed
validation-loss comparison. All logged losses/gradient norms are finite and
all optimizer steps are present. A's pre-clipping median gradient norm is
about17.8, maximum62.6 in the teacher arm, with clipping every update. That
shows sensitivity, not a demonstrated NaN or exploding-numerics failure.

B/C learn30.47M/60.95M residual parameters across200 projections; A learns
31.38M centroid/residual parameters. Reported changed BF16 weight elements
range about1.29–2.86B: those are **affected reconstructed entries**, not that
many trainable parameters, nor a measure of perturbation magnitude.

The learning rate starts at its maximum (B/C3e-5, A5e-6), decays without
warmup, and there is no parent-policy KL/trust constraint. Combining a narrow
hard-label corpus, short anchors, ending-biased sparse labels and broad
trainable corrections is consistent with destructive policy/knowledge drift.
These factors were not independently ablated here; this is the leading
interpretation, not an experimentally isolated causal proof.

## 5. Failure type changed: fluent, short, wrong is not progress

B main mean output length falls from7,198 tokens to201 for canonical CE,
1,711 for teacher8k and1,483 for teacher30k. Canonical CE parses100% of
answers and has no truncations, yet gets only143/560 correct. C canonical
similarly averages194 tokens with100% parsing while getting174/560.

B's parent has50 wrong contest responses:40 truncated and10 finished. The
teacher8k arm has112 wrong:24 truncated and88 finished; teacher30k has118
wrong:22 truncated and96 finished. C teacher has119 wrong with only2
truncated. **Reducing truncation by replacing reasoning with wrong answers is
not an accuracy gain.** In contrast, A teacher still wanders:66/126 contest
responses truncate, compared with13 for the parent, and none is correct.

Manual examples include a correctly written average formula evaluated
incorrectly, a quadratic equation silently changed into a parabola, invalid
geometry equalities and elementary counting errors. These are real regressions,
not just a formatting complaint. See [the worked cases](FAILURE-REVIEW.md).

The same inspection finds **five answer-correct responses among the eight
supplied C-QTIP fresh wrong excerpts**: percentage notation, three equivalent
set/inequality answers, and a correctly selected multiple-choice letter where
the reference stores its numeric option. We do not relabel the frozen246/256
score from a selectively inspected sample. A problem-aware, uniform regrade
of all candidates would be needed for an amended leaderboard. These few
false negatives cannot explain the188–194 paired losses in the trained B/C
models. They do warn against optimizing away valid mathematical answers.

## 6. What the implementation audit does and does not establish

Inspected trainer267, representation/export helpers, sampling/target indexing,
and the installed Transformers5.14.1 Qwen3.5 implementation. Selected logits
at position `p` predict `ids[p+1]`; there is no apparent extra shift. Truncated
prefixes do not get a fake EOS. Exports reload the pristine parent, so step384
does not accidentally stack step128's corrections. Training and export keep
the representation's BF16 rounding boundaries.

The local native smoke test passed unchanged-parent initialization, gradient
flow, exact exported/reloaded BF16 weights and logits on a tiny32-layer hybrid
Qwen model. **This is not full4B CUDA or HF-versus-vLLM parity certification.**
No definite causative training/export bug was found, but a full-size runtime
mismatch has not been ruled out by a tiny-model test or a package hash.

The earlier large-number grading overflow was fixed before completion. It
explains an interrupted scoring job, not the coherent wrong answers seen here.
All16 new exports fit; smallest charged margins are4,053,619 bytes for A,
31,925,107 for B and249,862,231 for C. Size rejection did not cause the result.

## 7. Global direction and the next decision

R48's canonical PTQ comparison moved B forward; R49's recurrent-output
precision reinvestment produced a useful contender. R50 then destroyed much
of that capability with learning. Earlier R42/R43/R47 also showed that loss
improvement or more trainable capacity does not guarantee generation gains.
We have a repeated **mismatch between loss improvements and retained generation
capability**, not evidence that
every compression method has been exhausted. MATH fresh performance of the
retained B/C controls is near a ceiling; their mixed contest performance is
not. The final target is HMMT-level A/B, so easier-panel saturation is not
the final project's ceiling.

Actions, in priority order:

1. **Keep the retained A/B parents and frozen submissions.** No R50 rebind.
   Let the already queued R51 AQLM representation jobs proceed; they do not
   depend on accepting these failed R50 corrections.
2. **Before spending days on another CE matrix, isolate the cliff cheaply.**
   Check full-size step-zero train/export/runtime agreement, then a few early
   generation checkpoints (e.g.8/16/32 updates) against the parent on a fixed
   development set. This is a targeted diagnosis, not another framework of
   checks. If quality collapses immediately, fix that before longer runs.
3. **Test the changed information/learning premise.** R51 already offers
   dense hard R1/QwQ demonstrations versus sparse labels and a better-matched
   HMMT target. Run a matched pilot first; dense loss or a named teacher is
   not a guarantee. Preserve the parent's policy and correct behaviours
   while adding capability; do not optimize only CE, brevity or parsing.
4. **Separate reasoning from scoring issues.** Use explicit HMMT development,
   repeated-seed accuracy and disjoint hard confirmation. Audit ambiguous
   reference/answer forms consistently. Do not train on this review's test
   examples or silently change scoring during an active experiment.

R51's source4B HMMT diagnostic will help quantify the compression gap on the
actual target. Its AQLM artifacts test a genuinely different representation.
Neither has a result in the supplied R50 files. R51 operational code and its
active contract were not changed by this review. Final submission remains
Track1 A/B only; there is no reason to start a new C sweep now.

## Review validation

Importer279 and its regression tests reproduce the archived counts, training
summaries and paired-flip identities; malformed counts/history are rejected.
The full local suite reports **635 passed, 7 skipped**, using the isolated
Transformers5.14.1 test dependencies. The separate R50 native smoke passed on
CPU. Neither result certifies full-size GPU training or official evaluation.
No training/evaluation runtime code, checkpoint or submitted repository was
changed in this review.
