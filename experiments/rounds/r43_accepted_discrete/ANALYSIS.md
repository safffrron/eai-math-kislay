# Round 43 — transfer evidence improves the shortlist, not the new algorithms

Reviewed **4 October 2026**. Research pauses here for mid-semester evaluation.
No new round, submission, upload, official smoke test or narrative checkpoint
was made. [Exact evidence](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r43_accepted_discrete/reviewed-evidence.json), [independent reconciliation](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r43_accepted_discrete/reviewed-response-metrics.json),
[failure review](FAILURE-REVIEW.md), and [mid-semester inventory](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/docs/planning/MIDSEMESTER-STATUS.md).

## Decision

- **A: prefer retained R41 hidden8 for the next submission check**, keeping R40
  solution-CE as the alternate. Main alone is inconclusive, but hidden8 now
  improves the independently sourced GSM family panel and formal composition.
  This is new evidence for an existing model, not a new R43 algorithm win.
- **B: shortlist retained R42 tile-weight and new R43 KL exchange.** Tile is
  strongest on this exposed main set; KL is slightly strongest on fresh GSM.
  Week5 protect-down remains a valid control and strongest on the diagnostic
  DeepMath subset. There is no across-panel dominant B winner.
- **Reject the tested A coordinate-update recipes for submission.** Acceptance
  checks avoided R42's catastrophic 1/560 collapse, but did not deliver a
  positive transfer result. B precision exchange is viable and size-compliant,
  yet its accuracy gains are inconclusive. Do not call this a frontier break.

## Completion, accounting and provenance

All expected surviving-candidate evaluation panels are present: **65 distinct
generation runs, 19,617 responses, 157,654,930 output tokens**, no reused aliases.
There are 55 confirmation runs (11 models × five panels) and 10 dev runs.
All score/count/taxonomy identities and paired nets reconcile. Every reported
accepted transaction satisfies the actual declared loss rule in its receipt.
All **14 packages** pass the current physical ceilings and report exact
round trips; restore receipts match their compressed SHA256 identities.

This establishes completion of the experimental evidence. The supplied text
is collector output, **not the final runner log**: 117/117 progress, final
cleanup, GPU count and wall-clock duration cannot be independently confirmed
from these three files. No rerun is needed for this analysis. Hashes fingerprint
all three attachments; full generations remain on Pandu, not in this review.

Frozen policy: full vocabulary, BF16, thinking, T=1, p=.95, k=20,
presence penalty 1.5, repetition penalty 1, **32,000 output tokens per question**,
research vLLM 0.19.1. This is not official vLLM 0.22/eval.sh certification.

GSM has **400 questions: 50 matched original families × four instances × two
variants**, evaluated at two seeds. The 800 responses are not 800 independent
questions. No historical family was excluded by the configured checks. This
is project-fresh, not proven pretraining-clean. Main560 and formal128 were
used previously; DeepMath179 is explicitly post-hoc diagnostic, not a new
holdout or proof-certified gold. No score or question was changed in this review.

## Matched results

GSM is the mean of seeds 4320 and 4330 over the same 400 questions. Physical
sizes include the self-contained container; A ceiling 864,000,000 B, B ceiling
1,728,000,000 B under the current conservative contract.

| Candidate | Main /560 | GSM /800 | Formal /128 | Diagnostic /179 | Physical bytes |
|---|---:|---:|---:|---:|---:|
| **A hidden8 (R41)** |230 / **41.07%**|240 / **30.00%**|82 / **64.06%**|62 /34.64%|847,700,737|
| A solution-CE parent (R40) |217 /38.75%|187 /23.38%|64 /50.00%|65 /36.31%|847,547,335|
| A centers, s768 |184 /32.86%|168 /21.00%|65 /50.78%|67 /37.43%|847,575,238|
| A GDN codes, s192 |169 /30.18%|106 /13.25%|25 /19.53%|50 /27.93%|847,550,844|
| A MLP codes, s192 |113 /20.18%|74 /9.25%|20 /15.62%|50 /27.93%|847,555,448|
| **B tile-weight (R42)** |515 / **91.96%**|679 /84.88%|128 /100%|162 /90.50%|1,715,523,380|
| **B KL exchange (R43)** |510 /91.07%|687 / **85.88%**|128 /100%|161 /89.94%|1,716,293,263|
| B Week5 protect-down, repack |503 /89.82%|683 /85.38%|127 /99.22%|167 / **93.30%**|1,709,568,252|
| B whole-weight (R42) |501 /89.46%|677 /84.62%|128 /100%|162 /90.50%|1,716,313,736|
| B KL+CE exchange (R43) |501 /89.46%|676 /84.50%|128 /100%|158 /88.27%|1,716,311,514|
| BF16 short2500 teacher, not compressed |522 /93.21%|743 /92.88%|127 /99.22%|173 /96.65%|Not A/B eligible|

## A: what changed and why the new arms failed

| Arm / endpoint | Accepted / attempted | Cumulative committed changes | Validation loss | Outcome |
|---|---:|---:|---:|---|
| all codes /192 |38/192|139,902 codes|.42324 → .45624 (+7.80%)|Dev21/128; no continuation/confirmation |
| MLP codes /192 |40/192|253,600 codes|.42324 → .44346 (+4.78%)|Dev35; eligible pilot chosen |
| MLP continuation /288 |62/288|405,468 codes|.42324 → .48728 (+15.13%)|Stopped by validation guard; s768 filename is **not** 768 completed steps |
| GDN codes /192 |30/192|74,697 codes|.42324 → .41279 (−2.47%)|Dev38; selected over longer endpoint |
| GDN continuation /768 |99/768|185,422 codes|.42324 → .45926 (+8.51%)|Dev32, no final-panel nomination |
| centers /192 |153/192|10,979,476 centers|.42324 → .38067 (−10.06%)|Dev38; continued |
| centers /768 |567/768|38,279,885 centers|.42324 → .37913 (−10.42%)|Dev45 vs parent's44, but main regresses33 |

Counts are cumulative edits, **not unique changed weights**. Center edits
affect all weights assigned that center, unlike individual code edits; these
columns are not interchangeable measures of intervention size. s768 histories
include the pilot and must not be added again to s192 histories.

The acceptance set is only **192 rotating optimization-probe questions**.
Each decision tests four; it does not guarantee non-increasing loss on the
other 188, the separate 16-question validation set, or free-running generation.
Revisiting groups can forget earlier probe improvements. The 15% validation
guard catches severe drift, not all harmful drift: all-code dev collapsed
despite only 7.8% validation worsening. The predeclared dev pilot stopped it.
MLP passed the permissive within-8pp pilot gate (27.34 vs34.38%), then failed
badly on main. These safeguards are not generalization guarantees.

Center learning shows the clearest **objective/behavior mismatch**: validation
improves 10.4%, dev improves one answer, and main loses **81 parent-correct
answers while gaining48**, net−33 (exploratory paired p=.00465). Main wrong
truncations fall53→14, but finished parsed mistakes grow289→357. Quicker
completion is not better reasoning. The supplied failures show erroneous
arithmetic, changed recurrence rules and unsupported conclusions, not just
missing boxes. GDN and MLP updates also harm composition: net−39/−44 formal.

This rejects these exact fixed-center proposals, data/objective/probe sizes
and center schedule. It does **not** exhaust discrete learning, prove that
PV-Tuning fails, or isolate a single causal defect. R43 is PV-inspired, not a
faithful replication. Native tests and exact encoding do not certify full-model
training/export forward equivalence; there is no new evidence of corruption,
and validation/dev damage precedes final evaluation.

### Why hidden8 becomes the preferred A candidate

Hidden8 adds13 main answers (69 wins/56 losses, p=.283), so main alone is weak.
It adds18 formal answers (37 wins/19 losses, p=.0222), and **53/800 GSM answers**.
The reported 50-family clustered GSM gain is **+6.625pp, 95% interval
[+2.625,+10.875]pp**. The harder P2 variant alone gains7pp, interval[+2.75,+11.5].
Main/formal are not independent new holdouts, but GSM is a useful transfer
confirmation for the retained hidden representation. Intervals are exploratory,
not multiplicity-adjusted; there is one training seed, and remaining GSM
language/label issues are noted in the failure review.

R41/R42/R43 main counts hidden vs CE were **231/232, 215/222, 230/217**.
Their closeness and changing rank prevent a claim of sweeping main dominance.
Keep both, prefer hidden8 for its broader latest evidence, and verify the
exact submission path before uploading. The submitted A was R39 long-KD,
not either of these; its official Week5 zero remains unexplained.

## B: real allocation changes, small and unstable accuracy gains

KL commits **70/96 swaps**; CE commits **69/96**. The final CLI's “0 committed
symbol/center changes” is a **reporting mismatch**, not a no-op: that counter
only inspected A's `changes` field. B records precision `commit` objects.
KL finishes with12 upgrades and12 downgrades relative to whole-weight;
CE with15 and15. Both retain36 low-bit MLP matrices, protect down/GDN/attention/
embeddings, and fit the 1.720GB build target **without size rollback**.

KL validation .10410→.10213 (−1.89%) ends above its best .09810; CE validation
.35120→.31843 (−9.33%). CE's larger objective reduction does not beat KL on
main or GSM. Again, calibration fit is an imperfect deployment proxy.

- Tile vs Week5: **22 wins/10 losses**, net+12 main, exploratory p=.05010.
  Fresh GSM−0.50pp, clustered interval[−3.25,+2.00]; diagnostic−5 answers.
- KL vs Week5:22 wins/15 losses, net+7 main, p=.324;
  GSM+0.50pp [−3.25,+4.125]; diagnostic−6 answers.
- KL vs its whole-weight parent:22 wins/13 losses, +9 main, p=.175;
  GSM+1.25pp [−1.50,+4.00]. Promising direction, not a proven gain.
- Tile vs whole-weight:23 wins/9 losses, +14 main, p=.0201; fresh GSM
  +0.25pp [−2.00,+2.625]. Do not choose solely on this exposed-panel contrast.

**Main is heavily MATH500-weighted.** Tile's net+12 over Week5 decomposes as
MATH500+13, AIME25±0, HMMT−1. KL's net+7 is MATH500+11, AIME25±0, HMMT−4.
Thus neither has demonstrated a competition-math gain over the submitted
control in this run. If the TA's hidden distribution emphasizes contests,
the main aggregate alone is particularly weak selection evidence.

R42→R43 main counts were whole **515→501**, tile **508→515**, Week5 **507→503**.
This reversal is a warning against ranking by one best historical number.
Both rounds use the same560 questions with different evaluation seeds; they
are repeats, not1,120 independent tasks. BF16522 vs523 is more stable but
does not eliminate candidate-specific sampling variance.

Provisional midsemester priority is **tile-weight** for main accuracy, with
**KL exchange** as the close independent-transfer alternative. Neither is a
scientifically established overall replacement for Week5 on an unknown test
distribution. Final choice waits for the TA contract, not another blind sweep.

## Global view and research pause

The productive steps remain calibrated mixed precision plus physical lossless
packing for B, and learned low-bit representations plus complete-solution
learning/hidden transfer for A. The precision codec is useful engineering;
this evidence does not establish a novel compression theorem or paper-level
algorithmic win. More successful parameter edits or lower teacher-forced
loss have repeatedly failed to predict independent math accuracy.

We have **not saturated A's benchmark**: hidden8 has30% GSM vs BF16's92.88%,
and64.06% formal vs99.22%. B's formal probe is saturated but main/GSM are not:
best B GSM85.88%, BF1692.88%. No claim of superiority to every published method.

Pause experimentation as requested. Preserve every packaged contender, the
unmodified evidence and failure examples, the source model and old submissions.
The [midsemester inventory](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/docs/planning/MIDSEMESTER-STATUS.md) records
candidate paths, caveats and the cleanup command. Do not change frozen weekly
repositories. New TA instructions and exact official verification come next.
