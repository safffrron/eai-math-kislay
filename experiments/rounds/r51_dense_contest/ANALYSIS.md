# Round 51 review — 17 November 2026

**Complete; no clear new frontier.** Retain B QTIP-out4 as the default, with
`b_sparse30k_s32` as a close, unsubmitted challenger. Retain the old A parent
only as a fallback: its HMMT performance is effectively noncompetitive.
No frozen submission or runtime result is changed by this review.

## Evidence and completion

The four owner-supplied Desktop files agree: standalone evidence and failures
match the archive. The archive contains358 regular JSON files, read without
extracting paths. The review cross-checks91 panel summaries/contracts,64 new
size-valid exports, paired counts, training histories and910 supplied failure
excerpts. The64 exports are58 learned snapshots plus6 new initializations, not
64 independent training runs. Twenty trajectories ran; only B-trellis stopped
early at32, with128/384 explicitly unrun under its declared rule. No missing
scheduled confirmation is visible in the supplied evidence.

All64 reported complete package sizes fit their respective864,000,000 and
1,728,000,000-byte conservative ceilings. The tightest margin is1,969,195bytes
for `a_block1`. Package hash/roundtrip claims are supplied receipts: the full
models and complete raw generations are not available locally for independent
hash verification or a uniform regrade.

Reproduce the review with `python scripts/281_review_round51.py <input-folder>`.
Inputs/provenance, unchanged evidence, compact metrics, selected excerpts and
the final text are archived beside this note under `review-*`/`reviewed-*`.

## Matched confirmation, not old MATH/GSM rankings

HMMT dev comprises30 Feb2025 and33 Feb2026 questions, repeated at three seeds.
The fractions below count189 responses to63 questions, NOT189 independent
questions or best-of-three accuracy. Seed5101 selected nominees; Nov30 and
hard Omni128 were confirmation-only and are now exposed to analysis.

| Candidate | HMMT dev, three-seed mean | Nov HMMT /30 | Hard transfer /128 | Decision |
|---|---:|---:|---:|---|
| B parent: R49 QTIP out4 |93/189 =49.21%|13 =43.33%|37 =28.91%|Keep default |
| B sparse30k, step32 |93/189 =49.21%|15 =50.00%|38 =29.69%|Retain close challenger; no robust superiority |
| B parent-KL/trust, step128 |80/189 =42.33%|13 =43.33%|42 =32.81%|Transfer tradeoff, not HMMT winner |
| A parent: R44 offline-JSD p2 |4/189 =2.12%|0|17 =13.28%|Fallback only |
| A sparse30k, step384 |2/189 =1.06%|0|14 =10.94%|Do not promote |
| A parent-KL/trust, step128 |2/189 =1.06%|0|11 =8.59%|Do not promote |

The B challenger trades18 parent-only answers for18 new-only answers over the
three dev draws. Its Nov gain is4 new versus2 lost; transfer is7 new versus6
lost. These are small paired differences. A descriptive question-cluster
bootstrap interval for the dev accuracy difference is approximately[-6.35,
+6.35]percentage points; it does not correct nominee selection or multiple
testing. The parent is right on all three draws for24 questions, versus20 for
the challenger. Equal aggregate accuracy does not mean identical reliability.

The full-precision adapted source scores36/63=57.14% at seed5101 only, versus
29/63 for B parent. Do not compare its single-seed score directly with a
three-seed mean, call it a theoretical ceiling, or predict the hidden score.
Older Week08/R46 models were not evaluated on this exact R51 suite; they are
not assigned fictitious current HMMT scores. No R51 candidate has been submitted.

## 1. Dense teacher imitation did not solve reasoning recovery

| B treatment | Dev at32 | Dev at128 | Dev at384 | Validation8 CE, start→end |
|---|---:|---:|---:|---:|
| Sparse64 labels/example |31/63|26/63|23/63|0.4740→0.4351 |
| Dense8k |18/63|16/63|16/63|0.4740→0.4174 |
| Dense30k cap |19/63|19/63|18/63|0.4740→0.4176 |
| Dense30k + parent KL |27/63|29/63|27/63|0.4740→0.4341 |
| Trellis LUT/factors, dense |16/63|unrun|unrun|0.4740→0.4325 at32 |

Dense30k supplies12,030,793 direct labels versus98,304 sparse labels: about122x.
The dense arm improves a fixed held-out teacher-forced loss but loses11
correct answers against B parent at seed5101 (13 lost,2 gained). This is
stronger evidence than merely seeing training CE decline. The validation set
is only8 examples at8k, not a long-context free-generation benchmark.

The behavioral tradeoff is decisive: B parent has26 truncated wrong and8
finished wrong at seed5101. Dense30k step384 has1 truncated wrong and44
finished wrong; trellis step32 has1 and46. Training makes them finish, but
often with unsupported mathematics. Therefore less truncation is not in itself
a recovery objective. On the repeated dev panel,73 of B parent's96 wrong
responses are truncated; this remains an opportunity, not a claim that all73
would become correct with additional tokens. The final policy stays32k.

Parent KL partly preserves B's reasoning behavior relative to unconstrained
dense learning. It does not establish an improvement over the parent. Sparse
step32 is promising only as light adaptation; continuing the same trajectory
to384 is harmful. Do not default the final round to longer broad CE training.

## 2. The30k label overstated the lengths actually exercised

The corpus contains1536 train examples:1108 DeepSeek-R1 and428 QwQ-32B
solutions. Completion lengths are1004 minimum,7335 median,19770 maximum.
Long-arm training actually reaches a19,478-token input;314 of384 updates
include an input above8192,38 above16384, and none above24576. Training
curriculum order explains why the maximum observed input is below the maximum
complete example. This is an8k versus up-to-about19.5k comparison, not a
demonstrated30k-training result.

The first32 updates of dense8k and dense30k both use790,889 labels and810,181
prefix tokens. Their18-versus19 correct difference at that point cannot be
attributed to longer context. Small numerical/run differences and stochastic
generation remain possible; full-model deterministic replay was not supplied.

Complete demonstrations were retained up to the cap; the collection did not
artificially append EOS at a truncated prefix. Final-answer checking and
heuristic deduplication do not certify every reasoning step or absence of
pretraining contamination.

## 3. AQLM suffered an initialization/calibration failure in this adaptation

Both cold additive models score0/63 and produce visibly degenerate text in
supplied excerpts. B starts with validation CE3.9966 versus its parent's0.4740.
After dense learning it reaches CE0.4600 but only7/63 dev. Fluency/loss recovery
is not restoration of contest reasoning. A remains0/63 throughout the additive
and PV trajectories.

There is a concrete calibration-quality warning: **27/200 B projections have
higher final exported reconstruction MSE than their residual-k-means starting
point**:15/96 MLP,11/32 attention,1/72 GDN. The worst is layer15 attention
`v_proj`,5.49x its initial MSE. Median first continuous-step-phase MSE is6.10x
initial for attention, before beam repairs some damage. `additive51.fit` keeps
the final iterate rather than the best measured representation.

This does not prove those27 projections cause all failure: initial and final
metrics also differ in BF16 storage, source-prefix calibration does not measure
end-to-end drift, and the hybrid embedding/protected-parameter recipe is our
adaptation. But this run is not a sound basis for declaring published AQLM
ineffective. Before extending it, preserve/evaluate initialization and best
calibration iterates, check exact native reconstruction, and locate layerwise
loss growth. Do not spend another large recovery run on a gibberish start.

## 4. More trainable capacity and local reconstruction were not enough

PV genuinely changes codes: the histories record1,275,993 A and106,474,639 B
code-change events across384 updates. These are events, not distinct lifetime
codes. B PV reaches3/63 versus5/63 for its matched fixed-code8k control; A both
remain0. This tests one bounded native adaptation, not all PV schedules.

All block-reconstruction windows improve their recorded held-out NMSE, yet
the A block starts score0 and truncate87.3–90.5% of prompts. B one-layer
Block-AP starts21/63 and reaches24/63 after dense learning; four-layer starts
16/63 and finishes16/63. Both are below B parent's29/63 seed5101. Window
NMSE is therefore an inadequate stand-alone selector for reasoning quality.

A joint protected-parameter training changes225 protected tensors but still
finishes0/63. Many BF16 trainable values change, so this is not a run in which
all updates rounded away. The count is not a census of unique effective
forward-weight changes. Strong clipping in A/PV suggests optimizer geometry
deserves scrutiny, but clipping is not proven to cause the plateau.

## 5. The trellis startup error was resolved, not silently ignored

The returned initialization report contains the200-projection audit and
`VERIFIED_TRELLIS_ROUNDOFF`. CPU reconstruction equals parent BF16 weights;
the listed worst post-rounding relative weight error is about2.60e-5. The
512-token hidden probe is0.02412 with KL0.0002257. This confirms the bounded
exception was exercised as documented, not that all runtime paths are equal.
Training then completed32 updates and was deliberately stopped after losing
13 correct answers, exceeding its12-answer early-stop threshold. Ordinary
dense arms with zero initial probe difference also regress, so blaming their
shared accuracy loss solely on this trellis roundoff is unsupported.

## 6. What changes for the final round

1. Preserve B parent and sparse32 as frozen fallbacks; do not replace them
   with the lower-loss dense checkpoints. Include the older submitted tile /
   R46 contender on the same HMMT policy before choosing a final artifact.
2. A needs a materially better low-bit starting representation or training
   mechanism, not another learning-rate sweep on a2%-HMMT parent. Test newly
   identified variable-rate/error-compensated approaches with actual complete
   bytes; do not equate theoretical entropy with an eligible package.
3. B needs capability-preserving, output-aware changes. The literature-gap
   audit motivates LFQ/deletion-style updates and entropy-aware precision
   allocation as different mechanisms; this review does not establish their
   availability, Qwen compatibility or expected gain.
4. Use paired generation checks early. Teacher CE, local MSE and faster
   termination are diagnostics, not success criteria. Dense imitation needs
   much stronger justification before another long run.
5. Measure the actual deployed model under the final evaluator policy; keep
   graders/versioned raw outputs separate. Reserve time before23 November for
   the physical submission and official verification, not only GPU training.

See [failure review](FAILURE-REVIEW.md) and the
[November12 literature-gap audit](../../../docs/research/LITERATURE-GAP-AUDIT-2026-11-12.md).
The final round is not built or claimed runnable by this analysis.
