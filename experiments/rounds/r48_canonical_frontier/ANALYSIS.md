# Round48 — reviewed2 November2026

**Complete:33 new configurations and3 retained controls. A real B advance;
C has complementary contenders; every new A recipe failed.** Reviewed counts,
build hashes and input-file SHA-256 values are in
[reviewed-metrics.json](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r48_canonical_frontier/reviewed-metrics.json). Raw server results are preserved.

## Matched comparisons

Main/GSM seed4510. Contest pools two seeds on the same63questions where
available; this is not126 independent questions. Fresh1024 was reserved before
R48 nomination, drawn from numeric/no-diagram public MATH/GSM TRAIN questions
with exact historical exclusions. It is now exposed, not pretraining-clean.

| Model | Main /560 | GSM /400 | Contest /126 | Fresh /1024 | Physical bytes |
|---|---:|---:|---:|---:|---:|
| A retained R44 offline-JSD p2 |243|143|3|565|858,313,332|
| B tile, Week08 submitted |507|343|71|949|1,715,523,380|
| B QTIP L16 |516|370|69|989|1,621,566,930|
| B QTIP L12 |508|364|64|987|1,621,566,937|
| C uniform6, unsubmitted |515|376|82|995|3,120,910,633|
| C HQQ6/embed4 |527|372|77|995|2,984,271,053|
| C QTIP4 |521|383|78|990|2,685,179,073|

B QTIP improves fresh by40/1024=3.91percentage points, with55 new-only versus
15 baseline-only answers. Errors75→35:53.3% fewer. Unadjusted exact paired
McNemar p≈1.65e-6 supports this panel's gain, not an unknown TA benchmark or
all mathematical reasoning. Main gains9 with22/13 flips; contest totals69vs71
do not improve. QTIP L16 is the new B research starting point; retain tile and
contest-specialized alternatives. Local memory.8/.9 differs between some R48
workers; batch/concurrency/policy remain explicit in original summaries.

C HQQ gains12 main answers with18/6 flips, but nomination used that exposed
panel. Its fresh tie has12 wins and12 losses, not identical predictions.
QTIP C wins GSM by7 but loses5 fresh (13 wins/18 losses). Keep uniform6 as
contest/control leader and HQQ/QTIP as real contenders. **C uniform6 is not
the submitted C model**; Week08 C was the older R18 nested-tail.

## What worked and what did not

- Canonical QTIP full-Hessian LDLQ/trellis materially outperformed our old B
  representation. The R24 parity-lattice proxy did not test or close QTIP.
  This is the clearest evidence that previous search coverage was incomplete.
- GPTAQ helps relative to GPTQ at B: default491vs481 main; longer calibration
  GPTAQ505/GSM361/contest28 versus GPTQ481/362/24. Still behind QTIP B overall.
  More calibration is not uniformly beneficial at C.
- Unprotected scalar B fails badly: HQQ176/560, SINQ194. Protecting GDN and
  attention improves these to391 and366, but not to QTIP quality. Smaller
  groups alone do not solve low-bit recurrent distortion.
- Higher C precision matters: HQQ6 gives527/560 versus HQQ4's503. HQQ5/embed8
  gives521. There is substantial unused physical room in QTIP C and GPTAQ C;
  nominal compression targets were not fully exploited by uniform4 bodies.
- QUASAR and Nota reconstructed author weights give511 and508 main; neither
  beats the retained C control broadly. QUASAR B recompression degrades badly.
  These test attributed author-trained sources and BF16 inference, not the
  complete original W4A4 kernels/training pipelines or their published claims.
- All six new A configurations are0 on their measured generation screens/
  panels. Uniform binary/ternary and untuned QTIP1/2 remain incapable of useful
  whole-model math here. This does not establish a universal10% impossibility.
- All33 new packages passed real size and exact-code export checks, with200
  native projections. Passing a codec round trip is not passing reasoning.

## Failure mechanism and wasted computation

See [failure review](FAILURE-REVIEW.md). QTIP B main has44 wrong answers:
33 truncated,11 finished wrong. Tile has53:7 truncated,46 finished wrong.
Second contest seed: QTIP27/31 wrong are truncated, tile3/25. Representation
quality improved, but long-horizon completion became the principal remaining
QTIP failure mode. It is not safe to call every32k truncation a wrong proof,
nor to claim unlimited tokens would fix all failures.

The full run generated49,446 responses and570,370,756 tokens. New A consumed
169,700,249 tokens despite zero accuracy; two zero-accuracy nominees alone
used65,288,339 confirmation tokens. R48's fluent-but-wrong stop rule and
mandatory top2-A nomination were inadequate. R49 requires positive correctness
and parses before expensive panels, and never fills a nomination with zeros.
Two A recovery probes are still permitted after cold failure to test a genuine
changed premise rather than declaring the entire compression family closed.

## External outcome, separately sourced

User-supplied professor email1 November reports Kislay's midterm B accuracy
**.40** (joint second, leader.44), C **.48** (second, leader.50). The email lists
only top2 in A (.16/.10), not Kislay's A score. **A=0 remains unconfirmed**.
Earlier scaled10-point leaderboard scores must not be called100% raw accuracy.
Do not infer hidden-test size from score increments or substitute local panels
for these official results. Frozen submissions are unchanged.

## Decision

Build [R49](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r49_precision_recovery/ROUND.md): targeted precision reinvestment
on QTIP, mixed GPTAQ4/8, and fixed-code diagonal recovery. Keep full-vocabulary,
BF16/T1/thinking/32k comparisons and add genuinely reserved confirmation.
AWQ/YAQA/AQLM/PV/VPTQ and original full-parameter training remain open; no
exhaustion, novelty, perfect-score or official-runtime claim is warranted.
