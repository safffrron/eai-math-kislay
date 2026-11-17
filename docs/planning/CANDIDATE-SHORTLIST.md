# Retained candidate shortlist

## Latest: R51 HMMT-first confirmation — 17 November 2026

All new R51 candidates below are **unsubmitted**. Week08 submissions remain
A hidden8/B tile/C R18 tail; they were not replayed on this exact R51 suite.
Dev repeats63 HMMT questions at3 seeds;189 is the response count, not sample
size. Nov30 and hard transfer128 selected nothing during the round.

| Candidate | HMMT dev correct /189 | Mean accuracy | Nov /30 | Transfer /128 | Decision |
|---|---:|---:|---:|---:|---|
| B R49 QTIP out4 parent |93|49.21%|13|37|Retain default |
| B R51 sparse30k step32 |93|49.21%|15|38|Retain close challenger, not established winner |
| B R51 trust30k step128 |80|42.33%|13|42|Transfer tradeoff; not HMMT promotion |
| A R44 offline-JSD p2 parent |4|2.12%|0|17|Fallback; noncompetitive HMMT |
| A R51 sparse30k step384 |2|1.06%|0|14|Do not promote |
| A R51 trust30k step128 |2|1.06%|0|11|Do not promote |

Source4B is36/63 at seed5101 only. B block1+dense384 scores24/63 at that seed;
not fully confirmed. B dense30k38418/63, trellis3216/63, best additive7/63;
these do not replace the parent. All64 new exports fit the reported conservative
ceilings. [Review and limitations](../../experiments/rounds/r51_dense_contest/ANALYSIS.md).
Older mixed AIME/HMMT tables below must not be sorted into this pure-HMMT table.

## Earlier: R50 reviewed — 8 November 2026; no new model promoted

All eight learned trajectories regress. Retain these six controls; none was
submitted as a new R50 model. **Week08 submissions remain A R41 hidden8,
B tile, C R18 nested-tail**; those three were not replayed in R50, so their
older scores are not mixed into this matched table. Main/GSM/contest reuse
matching R49 control evidence; fresh256 is a new panel, not R49 fresh1024.

| Retained candidate | Main /560 | GSM /400 | Mixed contest /126 | Fresh /256 | Status |
|---|---:|---:|---:|---:|---|
| A R44 offline-JSD p2 | 243 | 143 | 3 | 87 | Research parent; not submitted |
| B R49 QTIP out4 | 511 | 377 | 76 | 242 | Retain contest/GSM/fresh contender; not submitted |
| B QTIP | 516 | 370 | 69 | 234 | Retain main/size alternative; not submitted |
| C HQQ6/embed4 | 527 | 372 | 77 | 241 | Retain main leader; not submitted |
| C uniform6 | 515 | 376 | 82 | 241 | Retain contest alternative; not submitted |
| C QTIP | 521 | 383 | 78 | 246 | Retain GSM/fresh alternative; not submitted |

Contest repeats the same63 mixed AIME/HMMT questions at two seeds; not126
unique questions or pure HMMT. C-QTIP fresh includes five independently
identified answer-equivalence false negatives in its supplied wrong excerpts;
the recorded246/256 remains unchanged pending a uniform audit. No official
score prediction or statistically certified ranking of small control gaps.

Best nominated R50 treatments are still far behind: A teacher77main/26fresh;
B teacher8k199/54 and teacher30k180/49; C teacher177/52 and uniform-teacher
189/47. [Full comparison and decision](../../experiments/rounds/r50_stronger_teacher/ANALYSIS.md).
At that review R51 was unmeasured; its completed results now appear above.

## Latest: R49 matched confirmation —5 November2026

Fresh1024 here is **different from R48's**. Contest pools two draws of63questions.
None of the new contenders below has been submitted. Frozen Week08 models unchanged.

| Candidate | Main/560 | GSM/400 | Contest/126 | Fresh/1024 | Decision |
|---|---:|---:|---:|---:|---|
| A R44 offline-JSD p2 |243|143|3|555|Retain; not submitted |
| B R49 QTIP out4 |511|377|76|990|New broad challenger; R50 parent |
| B QTIP |516|370|69|984|Retain main/size alternative |
| B R49 out+attention4 |509|366|74|989|Retain alternative; not better than out4 |
| B tile |507|343|71|962|**Week08 submitted** |
| C HQQ6/embed4 |527|372|77|999|Main/fresh leader; R50 parent |
| C uniform6 |515|376|82|988|Contest leader; R50 alternative |
| C QTIP |521|383|78|993|GSM leader |
| C R49 GPTAQ GDN8/embed8 |519|378|80|994|Compact balanced alternative |
| C R49 QTIP gain KD |518|377|80|990|Not a broad improvement |

[Interpretation and selection caveats](../../experiments/rounds/r49_precision_recovery/ANALYSIS.md).
Week08 A hidden8 and C R18 nested-tail were not replayed in R49; their historic
scores are not silently mixed into this matched ranking.

Updated after R48 evidence/failure review, **2 November2026**. Maintain this
file after every round alongside the experiment trees. Purpose: distinguish
the best research model from the strongest eligible submission. Nothing
here authorizes uploading or replacing a frozen weekly submission.

## Current R48 matched confirmation

[Analysis](../../experiments/rounds/r48_canonical_frontier/ANALYSIS.md).
Counts below use the R48 policy/panels; two contest seeds share63 questions.
Fresh1024 is public TRAIN with exact exclusions, now exposed. It was not
used to choose the nominees. A dash is unmeasured, not zero.

| Candidate | Main /560 | GSM /400 | Contest /126 | Fresh /1024 | Submitted / decision |
|---|---:|---:|---:|---:|---|
| A R44 offline-JSD p2 |243|143|3|565|Not submitted; retain best research A |
| B QTIP L16 |516|370|69|989|Not submitted; new main/GSM/fresh frontier |
| B QTIP L12 |508|364|64|987|Not submitted; strong alternative |
| B tile |507|343|71|949|**Week08**; retain contest/control alternative |
| C HQQ6/embed4 |527|372|77|995|Not submitted; main leader, fresh tie |
| C QTIP4 |521|383|78|990|Not submitted; GSM leader |
| C uniform6 |515|376|82|995|Not submitted; retain contest/default control |

Other measured contenders (only one contest seed, no fresh confirmation):
B GPTAQ-long505/560,361/400,28/63; C GPTAQ526/560,372/400,39/63;
C SINQ6/embed4 524/560,371/400,36/63. Full33-arm results are retained in
R48 reviewed-metrics.json. These are not a cross-policy all-time ranking.

Week08 A was **R41 hidden8** (not replayed in R48), C was **R18 nested-tail**
(not uniform6; not replayed in R48). User-supplied official email reports
B.40/C.48; user's A score is not listed. Do not equate omission with0.
R49 is built but unmeasured. Frozen submissions remain unchanged.

## Historical R47 confirmation — no new broad winner

[Full analysis](../../experiments/rounds/r47_outcome_learning/ANALYSIS.md),
[checked failures](../../experiments/rounds/r47_outcome_learning/FAILURE-REVIEW.md).
Main/GSM seed4510; contest aggregates two seeds on63questions. Fresh256 was
withheld for R47, is now exposed and is not pretraining-clean certification.
All12 R47 packages fit; a physical export is not an accuracy promotion.

| Candidate | Main /560 | GSM /400 | Contest /126 | Fresh /256 | Decision |
|---|---:|---:|---:|---:|---|
| B tile |508|342|68|239|Week08; retain default |
| B R46 matched CE |506|336|76|240|Unsubmitted contest alternative |
| B R47 CE wave3 |442|300|66|219|Do not promote |
| B R47 RL wave3 |500|326|70|230|Do not promote; beats harmful CE, not parent |
| C uniform6 |525|372|78|248|Unsubmitted default research control |
| C R18 tail |522|371|74|248|Week2/Week08 submitted model |
| C R45 witness-JSD |523|374|77|249|Unsubmitted useful alternative |
| C R47 CE wave3 |465|278|66|195|Do not promote |
| C R47 RL wave3 |508|350|73|239|Do not promote |

A unchanged: R44 offline-JSD p2 **252/560 (45.00%)**, GSM282/800 (35.25%)
under its historical replay. No A evaluation in R47. At that point R48 had
no scores; the newer table is above. Keep this policy-specific shortlist instead of sorting
old stochastic maxima from incompatible panels into a fictitious global rank.

## Historical R46 matched panel

[Review](../../experiments/rounds/r46_verified_continuations/ANALYSIS.md).
Main/GSM use seed4510; contest pools two seeds on the same63questions.
GSM400 is50families, not400independent families. All counts retain old labels.

| Candidate | Main /560 | GSM /400 | Contest /126 | Decision |
|---|---:|---:|---:|---|
| B tile parent |508 (90.71%)|342 (85.50%)|68 (53.97%)|Week08; retain default |
| B matched canonical CE |506 (90.36%)|336 (84.00%)|76 (60.32%)|Retain contest alternative; not submitted |
| B repair CE |504 (90.00%)|336 (84.00%)|69 (54.76%)|Does not beat matched CE |
| B R45 verified CE |486 (86.79%)|330 (82.50%)|64 (50.79%)|Reject promotion |
| C uniform6 |525 (93.75%)|372 (93.00%)|78 (61.90%)|R47 training starting point; not submitted |
| C witness JSD |523 (93.39%)|374 (93.50%)|77 (61.11%)|Retain efficient alternative; not submitted |
| C R18 tail |522 (93.21%)|371 (92.75%)|74 (58.73%)|Week2/Week08; retain control |
| C early CE256 |521 (93.04%)|365 (91.25%)|76 (60.32%)|Truncation reduction is not broad improvement |

A remains R44 offline-JSD p2:252/560 and282/800; no new A evaluation.
No robust broad frontier was established. R47 subsequently measured the four
treatments; see the current confirmation table above.

## Historical R45 matched panel

[Review](../../experiments/rounds/r45_verified_repair/ANALYSIS.md). Counts below
share the R45 policy/seed; GSM800 and contest126 pool two seeds on400/63
questions. Do not compare those totals directly with the one-seed BF16 rows.

| Candidate | Main /560 | GSM /800 | Contest /126 | Status |
|---|---:|---:|---:|---|
| B parent tile |508 (90.71%)|681 (85.13%)|68 (53.97%)|Week08 selection; retain default |
| B scale50 |503 (89.82%)|694 (86.75%)|74 (58.73%)|1,720,920,448B; alternative, not submitted |
| C parent R18 tail |522 (93.21%)|741 (92.63%)|74 (58.73%)|Week2 model rewrapped for Week08 |
| C short2500 uniform6 |525 (93.75%)|753 (94.13%)|78 (61.90%)|3,120,910,633B; cheaper contender, not submitted |

No statistically robust broad replacement is established. C uniform6's
main/contest ranking reversed between R44 and R45. B verified-CE ties scale50
on dev144/176 with fewer tokens; C witness-JSD ties uniform6 at150/176 with
fewer tokens. Neither received R45 full confirmation. R46 fills that gap
instead of treating their unmeasured panels as losses. C verified-CE also
has150/176 but3 truncations; early-step recovery is a separate R46 treatment.
A was not replayed: R44 offline-JSD p2 remains252/560,282/800, not submitted.
No new upload/official-score claim. R46 subsequently confirmed these contenders;
see the current table above rather than treating the old unknowns as scores.

## Historical R44 matched panel

[Review](../../experiments/rounds/r44_prefix_recovery/ANALYSIS.md). GSM pools two
seeds on400 related questions, contest two on63; not800/126 independent items.

| Candidate | Main /560 | GSM /800 | Contest /126 | Status |
|---|---:|---:|---:|---|
| A offline-JSD p2 |252|282|5|New contender;858,313,332B; not submitted |
| A parent hidden8 |220|234|1|Week08 selected/submitted model; old baseline |
| A reverseKL p1 |212|281|2|Transfer alternative; no broad promotion |
| B parent tile |517|677|73|Retain default; Week08 selected/submitted model |
| B offline-JSD p2 |509|709|68|GSM specialist;1,720,929,626B; not submitted |
| B reverseKL p2 |509|683|74|No broad promotion; not submitted |
| C parent R18 tail |525|746|82|Retain default; Week2 model rewrapped for Week08 |
| C uniform6 |523|747|73|Source/codec control; not submitted |
| C static-JSD p2 |523|741|76|No promotion; not submitted |
| C reverseKL p1 |524|743|78|No promotion; not submitted |

Week08 release/verification details remain in the release record; this table
does not establish receipt of a Google Form or unknown hidden evaluator score.
BF16 short2500 reference:528/560,748/800,80/126. Do not mix these seeds with
historical maxima. R45's newer matched replay is above.

## Historical R43 matched panel — decision-time status preserved

[Full review](../../experiments/rounds/r43_accepted_discrete/ANALYSIS.md),
[exact retained package paths/hashes](MIDSEMESTER-STATUS.md).
GSM mean averages two seeds on400 questions in50 original families, not800
independent questions. Diagnostic179 is post-hoc, not the old full audit256.
No new upload or official eval.sh certification; awaiting the TA instructions.

| Candidate | Main /560 | Fresh GSM mean | Formal /128 | Diagnostic /179 | Selection/submission |
|---|---:|---:|---:|---:|---|
| A R41 hidden8 |230 (41.07%)|30.00%|82 (64.06%)|62 (34.64%)|**Preferred A**, not submitted;847,700,737B |
| A R40 solution-CE |217 (38.75%)|23.38%|64 (50%)|65 (36.31%)|Alternate A, not submitted;847,547,335B |
| A R43 centers s768 |184 (32.86%)|21.00%|65 (50.78%)|67 (37.43%)|No promotion |
| A R43 GDN codes s192 |169 (30.18%)|13.25%|25 (19.53%)|50 (27.93%)|No promotion |
| A R43 MLP codes s192 |113 (20.18%)|9.25%|20 (15.62%)|50 (27.93%)|No promotion; longer run early-stopped |
| B R42 tile-weight |515 (91.96%)|84.88%|128 (100%)|162 (90.50%)|**Main-priority contender**, not submitted;1,715,523,380B |
| B R43 KL exchange |510 (91.07%)|85.88%|128 (100%)|161 (89.94%)|Transfer alternative, not submitted;1,716,293,263B |
| B Week5 protect-down |503 (89.82%)|85.38%|127 (99.22%)|167 (93.30%)|**Submitted Week5**, official6.4;1,709,568,252B research repack |
| B R42 whole-weight |501 (89.46%)|84.62%|128 (100%)|162 (90.50%)|Retained alternate;1,716,313,736B |
| B R43 KL+CE exchange |501 (89.46%)|84.50%|128 (100%)|158 (88.27%)|No promotion;1,716,311,514B |

Hidden's GSM gain over CE is+6.625pp, reported family interval[+2.625,+10.875];
main gain alone is inconclusive. B tile/Week5 main p=.0501; tile GSM−0.5pp
with interval crossing zero. Tile gains13 MATH500 but loses1 HMMT; KL gains11
MATH500 but loses4 HMMT. No dominant B across panels/contest distributions.
Old Week5 A long-KD remains **submitted**, official0 with unexplained cause;
not replayed in R43. C unchanged, historical table below. Do not pad to15
with unmatched or invalid models. All fourteen R43 containers remain retained.

## Historical R42 matched panel (superseded for current selection)

[Round42 review](../../experiments/rounds/r42_constraint_codes/ANALYSIS.md):
all new containers size-pass. Main560/full-vocab TA-style; audit is now fresh
DeepMath256 averaged over2 seeds, **not R41 Omni**. No R42 submission or official
eval.sh test. Highest main is a contender, not proof of superior hidden accuracy.

| Candidate | Main /560 | Fresh DeepMath mean | Physical bytes | Selection/submission |
|---|---:|---:|---:|---|
| A R40 CE parent |222 (39.64%)|41.21%|847,547,335|Default A; not submitted |
| A R41 hidden8 |215 (38.39%)|42.38%|847,700,737|Close alternate; not submitted |
| A R42 fixed+constraint |222 (39.64%)|36.13%|847,934,469|Dev nominee; no promotion, audit regression |
| A R42 fixed |210 (37.50%)|32.23%|847,923,198|No promotion |
| A R42 movable |1 (0.18%)|2.73%|856,394,353|Collapsed; do not submit |
| A R42 movable+constraint |1 (0.18%)|0.98%|856,607,574|Collapsed; do not submit |
| B R42 whole-weight |515 (91.96%)|81.25%|1,716,313,745|New eligible main-strong challenger; not submitted |
| B R42 tile-weight |508 (90.71%)|82.23%|1,715,523,389|Balanced new alternative; not submitted |
| B Week5 protect-down |507 (90.54%)|83.98%|1,709,568,252 repack|**Submitted Week5**, official6.4; strongest current dev/audit |
| B R42 tile-activation |499 (89.11%)|80.86%|1,715,373,841|No promotion |
| B x_gdn reference |513 (91.61%)|82.62%|1,796,857,816|Over20%; not eligible |

Whole vs Week5 main18wins/10losses, paired p=.185; audit−2.73pp interval
[−5.86,+0.39]. Do not displace the submitted control solely on exposed-main
selection. A Week5 long-KD remains the submitted A (official0, cause unknown),
not replayed in R42. Earlier retained contenders/rankings below retain their
original panels; do not mix them into this new audit. [Failure review](../../experiments/rounds/r42_constraint_codes/FAILURE-REVIEW.md)
flags semantic question/answer mismatches without changing scores.

## Selection policy and historical R41 panel

The owner now wants **best models submitted, not held in strategic reserve**.
Best means measured accuracy under the relevant policy, actual target-size
compliance and official evaluation compatibility, not the highest isolated
score. No new upload in this review; previously submitted repos stay frozen.

| Candidate | Main560 | Fresh Omni mean | Complete package bytes | Current decision |
|---|---:|---:|---:|---|
| A R40 solution CE |232/560 =41.43%|55.00%|847,547,333|Default next A candidate; official smoke pending |
| A R41 hidden8 |231/560 =41.25%|55.75%|847,700,737|Close contender, paired gain inconclusive |
| A R40 hidden KD |207/560 =36.96%|56.50%|847,543,175|Audit/main trade-off, not universal winner |
| A R41 CE16 |211/560 =37.68%|54.50%|847,701,088|No gain over R40 CE |
| A R39 long-KD |211/560 =37.68%|51.00%|847,371,971 repack|**Submitted Week5**, official score0, cause unreported |
| B x_gdn |512/560 =91.43%|89.25%|1,796,857,816|**Over20% by68,857,816B**, not eligible |
| B R34 |506/560 =90.36%|88.75%|1,770,638,860|**Over20% by42,638,860B**, not eligible |
| B Week5 protect-down |505/560 =90.18%|89.75%|1,709,568,249 repack|**Submitted Week5**, score6.4; strongest eligible main reference |
| B R41 balanced |498/560 =88.93%|90.25%|1,721,318,362|Fits, but no demonstrated overall improvement |
| B R41 uniform |492/560 =87.86%|89.00%|1,721,322,964|Fits, loses main13 net |

Same-policy comparison, not a cross-bucket ranking. Two audit seeds share200
questions; nomination receipt confirms the names shown. All intervals
for new-arm audit gains include zero. Other retained A: R40 plain KD dev35%,
R41 relational8 dev34%, R41 CE8 dev29%, all size-passing but no new main/audit.
[R41 analysis](../../experiments/rounds/r41_solution_transfer/ANALYSIS.md) records
all13 packages and legacy controls. No padded top15 or invented test results.
The [raw failure review](../../experiments/rounds/r41_solution_transfer/FAILURE-REVIEW.md)
does not change the ranking: R40 CE is default A, no new B dominance established.
Complementary correct answers across models are research evidence for training-
only consolidation, not a new candidate or a legal ensemble score.

Week5 public rows checked16 September confirm Genya A0/B6.4, Track2 requested
but Track2 scores/remarks blank; Itachi also B6.4. Old "ready, form not confirmed"
statuses below are superseded. Frozen uploads remain847,371,973B and
1,709,568,267B; container metadata explains small research repack differences.

**Week5 eligibility warning (2026-09-13):** the newly supplied public TA
evaluator uses an 8.0585 GiB **text-only** denominator, not the full-HF research
denominator below. Current bucket labels remain historical research labels,
not submission certification. Its format discovery and serving vocabulary
policy also differ. See the [compatibility audit](../operations/WEEK05-SUBMISSION-COMPATIBILITY.md)
before selecting or uploading any contender. Week5 selects **A R39 long-KD**
and **B budget protect-down**. **Pandu verified A at847,371,973 bytes with offline
BF16 restoration; the initial AutoRound-200 choice is1,852,802,645 bytes and
SIZE_REJECTED under the new20% rule.** No new B candidate is yet certified
below1,728,000,000 bytes and better than Week2 on the matched main screen.
The budgeted extension now has three size-passing new B models at19.75–19.76%.
Protect-down ties the matched Week2 main507/560, versus spread-depth501/560;
gate95/100 and dev36/100 do not establish superiority. The owner explicitly
selected protect-down for a trial20% release despite the tie. Its exact payload
is1,709,568,267 bytes, SHA256
`c188ad0e9ab98647539ad2dfdea28dacf3830d3e2cfbfd4aab379ab8317d3fce`.
Keep these separate from historical masked-policy rankings. Details and raw
evidence are in the compatibility audit linked above. Both selected A and B are
HF-uploaded/hash-verified and passed the official local eval.sh sample on Pandu:
each 2/2 correct, status=ok, exit0, verified=true; measured size_frac0.097924
and0.197568. This is integration evidence, not a new accuracy frontier. The
unchanged official script used an explicit vLLM0.22.0+cu129 dependency source.
Ready for the owner's Week05 form submission; no form receipt confirmed.
x_gdn/R34 B reserves remain private; tested submission files remain frozen.
The owner has requested the same two entries for Track2; the final submission
READMEs now explain prospective packed-weight CUDA computation and explicitly
disclaim measured speedup or target-percentage VRAM from the BF16 eval.sh test.

## Reading the list

R39's [response review](../../experiments/rounds/r39_horizon_residual/FAILURE-REVIEW.md)
supports A's provisional audit gain after clustering repeated seeds by question
(+6.33pp,95% bootstrap interval+3.50 to+9.33pp), but wrong finished answers also
increase37→72. B's interval includes zero; reserve/trial designations below are
unchanged historically. R40 is now complete; the same-run panels below supersede
its former unmeasured status without overwriting prior observations.

- Do not sort one leaderboard across buckets, benchmarks or decoding policies.
  A slot number below is a watchlist identifier, **not a statistically established
  cross-round rank**. Scores retain their originating round; never cherry-pick
  a model's most favorable stochastic invocation as its guaranteed accuracy.
- Main means 560 questions, gate means 100. Neutral and Qwen columns are
  temperature1/thinking/32k but differ in top-p/top-k/presence penalty.
  Historical deterministic/rp1.20 scores are separated.
- Historical research size ceilings are A931,982,809 / B1,863,965,619 /
  C3,727,931,238 bytes. These are not current submission ceilings: Week5 uses
  strict TA size_frac and conservative complete-file ceilings A864,000,000 /
  B1,728,000,000 bytes. Only explicitly measured Week5 packages are certified;
  a historical B contender may fall into40% under the updated rules.
- **RESERVE** below is a historical designation, not an instruction to withhold
  a stronger eligible model. Before packaging, check retained files or reconstruct,
  hash and charge the complete representation, then smoke-test decompression.
  Historical successful evaluation does not prove the artifact still exists
  on Pandu after cleanup. Do not keep every BF16 restore solely for this list.
  `scripts/176_cleanup_completed_training.py` removes only allow-listed old
  restores/training intermediates; all packed candidates/adapters are excluded.
- R38 Omni/DeepMath scores are frozen **verifier scores**: supplied failure
  excerpts reveal false negatives and malformed questions. Do not replace them
  with favorable hand corrections. See [failure review](../../experiments/rounds/r38_learned_representation/FAILURE-REVIEW.md).

## B / 20% — current submission-policy screen

These four rows share the Week5 budget screen's full-vocabulary BF16 TA-style
policy in research vLLM0.19.1. Do not merge them with the historical
neutral/Qwen-policy table below or call them official hidden-test accuracy.
Main560 and gate100 overlap; dev100 is exposed. R40's separate masked-policy
results below must not be inserted into this full-vocabulary submission panel.

| Model | Gate100 | Dev100 | Main560 | TA size_frac | Submission status |
|---|---:|---:|---:|---:|---|
| Week5 protect-down |95%|36%|507/560 =90.54%|0.197568|HF-uploaded, official sample verified; **Week5 ready**, form not confirmed |
| Week2 R18 JSD-r8 control |90%|37%|507/560 =90.54%|not repackaged here|**Submitted Week2**, both tracks; same model replay, not a new submission |
| Week5 spread-depth |94%|39%|501/560 =89.46%|0.197561|Size passing; not submitted, official eval.sh not run |
| Week5 min-change |92%|36%|not promoted|0.197535|Size passing; not submitted, official eval.sh not run |

Source: [budget evidence](../operations/week05-budget-evidence.json).
Only protect-down is the selected B release; its same-score main tie does not
establish equivalence problem by problem or on the hidden evaluation. The two
official sample questions are a compatibility check, not leaderboard evidence.

## R40 same-run audit and shortlist update

Fresh numeric DeepMath300, seeds4010/4020; neutral T1/thinking32,768 with
research vocabulary masking. Not the R39 Omni population or official TA test.
No R40 model has been submitted or certified under current TA-size ceilings.

| A contender | R40 gate /100 | Dev /100 | Audit /300 by seed | Mean audit | Retention / submission |
|---|---:|---:|---|---:|---|
| **R40 diverse solution CE** |18|20|129 /104|**38.83%**|Provisional new A reference; raw900,752,547B, final package unchecked |
| **R40 hidden KD** |24|14|113 /99|**35.33%**|Co-retain; CE advantage over hidden inconclusive; raw900,749,367B |
| R39 answer CE |—|—|67 /82|24.83%|New same-audit control; raw900.753MB |
| **R39 long KD** |26|8|69 /64|22.17%|**Week5 ready**, exact847,371,973B package verified; form not confirmed |
| R39 short KD |—|—|48 /44|15.33%|Same-audit horizon control |
| R40 diverse KD |20|17|not nominated|—|Keep missing causal control; raw900,750,003B |
| R40 block QAT |20|13|not nominated|—|One-pass recipe does not earn expansion; raw900,750,647B |
| R40 repeat KD |16|12|not nominated|—|Matched extra-update control; raw900,749,367B |

CE/hidden paired audit gains versus parent: +16.67pp[12.33,21.00] and
+13.17pp[9.33,17.00]. CE-minus-hidden interval[−0.17,+7.17]pp. Keep both
instead of claiming a strict rank. Five new A endpoints bring the tracked
history to14, but not14 strong eligible competitors. Existing nine endpoints
remain in their original R38/39 panel below.

| B contender | Neutral main /560 | Qwen main /560 | Audit /300 by seed | Mean audit | Disposition |
|---|---:|---:|---|---:|---|
| **x_gdn** |495|513|228 /232|**76.67%**|Neutral/hard-math reserve unchanged; size package unchecked for current20% |
| R39 full-solution adapter |503|512|223 /235|76.33%|Mixed trial; no clear fresh advantage |
| R40 full uniform |499|512|227 /226|75.50%|Secondary trial only; no demonstrated win |
| R40 full balanced |492|512|220 /212|72.00%|Audit regression; deprioritize this27-hard-ID recipe |
| R40 repair balanced |496|—|not nominated|—|Gate88/dev23; no fresh promotion |

All three new B packages are1,857,143,781 raw charged bytes, above current
TA1,728,000,000. Do not confuse their historical research eligibility with
the verified Week5 protect-down package. New arms supplement the historical
15-model watchlist; they do not automatically displace stronger reserves.
Sources: [R40 evidence](../../experiments/rounds/r40_assignment_data_frontier/reviewed-evidence.json),
[review](../../experiments/rounds/r40_assignment_data_frontier/ROUND.md).

## B / historical research budget — 15-model watchlist

Primary reserve: **x_gdn** for neutral T1/hard math. Secondary-policy reserve:
**R34 mlp4_v24k**. We do not yet have 15 independently confirmed contenders
under one current evaluation contract. The last entries are historical or
gate-only research fallbacks, not equally strong submission candidates.

| Slot | Model / source round | Neutral main560 | Qwen main560 | Other evidence | Disposition / submitted |
|---:|---|---:|---:|---|---|
| 1 | x_gdn, R36 model / R39 evaluation | 89.64% | 91.61% | Numeric audit58.33%/58.33%; prior R38 broad Omni46%/45% | **RESERVE**; not submitted |
| 2 | R34 mlp4_v24k | 86.79% (R38) | 91.79% (R39) | R38 broad Omni40%/39%; deterministic90.54% in R34 | **RESERVE**, Qwen-policy reference; not submitted |
| 3 | Full-solution rank8 on x_gdn, R39 | 88.75% | 90.89% | Numeric audit60.33%/61.00%; +6/+8 but main−5/Qwen−4 against same-run x_gdn | **New mixed trial contender**, not submitted |
| 4 | AutoRound-200, R36 | 88.75% | 91.96% | R36 RIMO146/335; R35 confirmation260/280 vs R34 261 | Trial shortlist; not established superior; not submitted |
| 5 | x_late, R36 | 87.68% | 91.96% | No post-nomination fresh audit | Exploratory trial shortlist; not submitted |
| 6 | x_early, R36 | 88.04% | 91.61% | Fresh RIMO129/335 vs R34 149: failed transfer | Deprioritized despite main score; not submitted |
| 7 | hart_gdn_r16, R37 | 87.68% | 91.79% | Hard-dev39/100 vs R34 42; underpowered training | Research fallback; not submitted |
| 8 | gdn_kd_r16, R37 | 86.61% | 91.61% | Hard-dev40/100 vs42 | Research fallback; not submitted |
| 9 | gdn_state_r16, R37 | 85.89% | 91.79% | Nominee loses23/12 RIMO answers across seeds | Deprioritized; not submitted |
| 10 | R18 JSD-r8 on R13, R37 replay | 86.07% | 88.93% | R23 freeze87.1% historical main,44.4% holdout | **SUBMITTED Week2**, both tracks |
| 11 | R13 m3l4a8e8/token-zlib | — | — | R34 deterministic493/560=88.04%; R23 historical85.0% | **SUBMITTED Week1**, both tracks; adapter-free fallback |
| 12 | R34 mix64_activation | — | — | R34 deterministic501/560=89.46% | Historical alternative; T1 trial needed; not submitted |
| 13 | R34 mix64_fisher | — | — | R34 deterministic500/560=89.29% | Historical alternative; T1 trial needed; not submitted |
| 14 | R34 mix72_fisher | — | — | R34 deterministic493/560=88.04% | Historical fallback; not submitted |
| 15 | lookahead_all_r8, R37 | not run | not run | Neutral gate92/100; hard-dev37/100 vs42 | Gate-only, **not a confirmed close competitor** |

R39 added the full-solution candidate and displaced the gate-only hart_joint_r8
from this bounded watchlist, not from the experiment history. Its gate92/100
and dev37/100 remain recorded in R37. Full-solution charges1,857,143,781 bytes
(margin6,821,838); base x_gdn SHA, adapter path and all charged components are
in the R39 record. Retain the physical adapter, not an unnecessary BF16 restore.
R38 x_gdn neutral90.00%/Qwen91.25% and R34 Qwen92.32% remain prior observations,
not erased by the latest seed replay. R39 numeric audit is a different population
from R38 broad Omni: do not treat their raw percentage change as improvement.

Same-run neutral-main ranking in R37 (six measured models): x_gdn90.00 >
hart_gdn87.68 > gdn_kd86.61 > Week2 86.07 > gdn_state85.89 > R34 85.71%.
R38 replays only the first and last of these, and R34 changes to86.79%.
Do not combine those two invocations into a false exact rank for all six.

Historically, for an informative trial while withholding both reference models,
**R39 full-solution and AutoRound-200 were candidates to discuss**, with x_late a
less-tested alternative. R39 has fresh but inconclusive audit gains and loses
both main policies; AutoRound has older, broader comparison evidence. There is
no matched evidence ranking these two. This is not permission to submit or a
claim they must score below the reserves on the hidden grader. A known fresh
regression such as x_early should not be selected just because its main score
looks close. Preserve a frozen model/version and local score for any trial.
This historical advice is superseded for Week5: AutoRound-200 failed the stricter
size test, and the owner chose its budget protect-down derivative instead.
None of the reserve entries is automatically certified as current20% eligible.

Sources: [R39](../../experiments/rounds/r39_horizon_residual/reviewed-evidence.json),
[R38](../../experiments/rounds/r38_learned_representation/reviewed-evidence.json),
[R37](../../experiments/rounds/r37_hart_checkpoint/reviewed-evidence.json),
[R36](../../experiments/rounds/r36_policy_architecture_frontier/archived-summary.json),
[R34](../../experiments/rounds/r34_resolved_precision/archived-summary.json),
[Week1](../weekly/WEEKLY-CHECKPOINT-1.md), [Week2](../weekly/WEEKLY-CHECKPOINT-2.md).

## A / historical R38–39 panel — nine endpoints

The first five rows use R39 neutral T1; the last four are R38 signal24 diagnostics.
Signal is nested in gate, not independent confirmation. R39 numeric audit and
R38 broad Omni are explicitly different populations. No A form submission is
confirmed yet; long-KD is now uploaded and verified for the planned Week5 entry.
The R40 panel above adds five endpoints and new audits of R39 short/answer CE;
“no fresh audit” below describes the original R39-only evidence, not today's status.

| Model | Physical MB | R39 gate100 | R39 exposed dev100 | Other evidence | Status |
|---|---:|---:|---:|---|---|
| R39 long KD |900.750 research /847.372 Week5|24%|7%|Numeric audit67/300=22.33%;68/300=22.67%|**Week5 ready**, exact lossless re-encoding uploaded and official sample verified; form not confirmed |
| R39 long KD + answer CE |900.753|20%|14%|No fresh audit|Retain stronger dev trade-off, not broadly dominated |
| R39 short KD |900.751|19%|11%|No fresh audit|Matched continued-training/horizon control |
| R39 long CE + rank16 GDN |919.277|19%|13%|18.48MB extra tensor payload, no win over CE alone|Retain experiment identity; deprioritize rank escalation |
| R38 direct + global parent |900.751|12%|9%|R39 numeric50/300=16.67%;47/300=15.67%; R38 gate13%, broad Omni9.67%|Prior reference; retain for matched controls |
| R38 direct local |900.754|—|—|R38 signal1/24|Local/global diagnostic |
| R38 progressive local |900.758|—|—|R38 signal1/24|Weak screen, not established zero true accuracy |
| R38 progressive + global |900.754|—|—|R38 signal0/24|Current schedule rejected for promotion |
| R38 cold learned-centroid |900.746|—|—|R38 signal0/24|Incoherent control |

Four R39 endpoints enter without deleting the earlier controls. Long KD has
31,232,666 bytes reported headroom; SHA
`6a3b5dd4c5e4cce80278c63b6fc92bae41a1152b3cd5ae0b25ff7592b9d9b8d1`.
Other exact hashes/costs are in the R39 training reports in
[reviewed evidence](../../experiments/rounds/r39_horizon_residual/reviewed-evidence.json).
The research SHA above is not the re-encoded Week5 file SHA. The latter is
`d47a75531e1bfac0482606e705a3e7366c1e3494fa76b25c0cfcd391843f4338`;
847,371,973 physical bytes, official size_frac0.097924, exact representation
roundtrip and BF16 restore verified. This operational eligibility does not
improve its research scores: audit truncation remains65.67%, and dev does not
improve in that original R39 comparison. R40 now audits short/CE on its separate
DeepMath population; the residual still has no such confirmation.
The1,077.115MB R38 two-bit bridge scores4/24 and23/100 but is **not A**; keep
as a compression-path diagnostic, not a tenth A contender.

## C / 40% — 15 historical near-top designs

No C experiment ran in R39. No current T1 C bake-off exists. This is a historical n560/greedy-rp1.20
watchlist, not a present-day TA-policy ranking. Pre-R33 execution had known
replay instability; early rows also mix simulated allocations and physical
artifacts. Scores below are historical observations, not comparable physical
submission certificates. Later checks are shown instead of hiding regressions.

| Model | Historical n560 accuracy | Later evidence / disposition |
|---|---:|---|
| R18 nested answer-tail Fisher | 94.6% | R23 91.8%; R27 reset91.6%; **SUBMITTED Week2**, both tracks |
| R16 physical raw scales, seed1501 | 93.2% | R23 91.8%; physical comparison fallback |
| R15 sequence seed1501 block64 | 93.0% | Allocation screen; physical descendant is R16, not an independent submission-ready duplicate |
| R14 short block64 | 92.9% | R23 92.9%; **SUBMITTED Week1**, both tracks |
| R19 EOS allocation | 92.7% | Historical alternative; not submitted |
| R15 sequence seed1502 block64 | 92.7% | Allocation screen; not submitted |
| R18 nested full Fisher | 92.5% | Historical physical alternative; not submitted |
| R17 Fisher b3359 | 92.5% | Historical physical alternative; not submitted |
| R14 short block16 | 92.5% | Allocation screen; not submitted |
| R19 tail-plus | 92.3% | Failed paired comparison to R18; not submitted |
| R19 tail-consensus | 92.3% | Failed paired comparison to R18; not submitted |
| R16 power-of-two scales | 92.3% | Same-byte scale-codec alternative; not submitted |
| R13 short activation allocation | 92.3% | Historical tensor allocation; not submitted |
| R17 square-root Fisher b3359 | 92.1% | Historical physical alternative; not submitted |
| R14 short block4 | 92.1% | Allocation screen; not submitted |

This panel deliberately exposes that fifteen historical designs are **not
fifteen retained, independently confirmed competitive models**. Do not spend
storage retaining every rebuildable variant. Use the
[record ledger](../../experiments/records/) for each named R13–R23 observation;
[Week2](../weekly/WEEKLY-CHECKPOINT-2.md) fixes the actual submitted choice and
[R27](../../experiments/rounds/r27_measurement_reset/ROUND.md) records the reset.

## Mandatory update after each round

1. Update the latest comparable score, exact artifact identity/charged size
   when available, benchmark, policy, seed and evidence link; preserve older
   conflicting results rather than overwriting them with the maximum.
2. Report which candidates entered/left the watchlist and why. Keep reserves,
   possible trials, submitted versions, failed transfers and gate-only screens
   distinct. Do not fill empty A slots with zero models just to reach15.
3. Record retention as last verified or unknown; confirm files before packaging.
   Scores and recipes survive even if a reproducible intermediate was removed.
4. Keep research frontier selection separate from the user's chosen trial
   submission. No automatic upload, public release or weekly model replacement.
