> Historical snapshot preserved on 13 October 2026. Old pending actions are not current instructions. See the [current handoff](../HANDOFF.md).

# Handoff — R43 reviewed; research paused for mid-semester

**5 October 2026 submission preparation:** new releases use `25M2111/Week08/`
per the latest 15:53 TA clarification; old Week01/02/05 trees stay frozen. Selected exact
R43 packages: A hidden8 and B tile-weight. Owner now reports the complete A/B
upload/eval.sh block succeeded; exact receipts not pasted, no score invented.
C selection changed to the **exact Week2 R18 nested-tail** artifact, repackaged
without calibration/training and with all decoded BF16 text weights checked.
See [operational commands/status](../operations/MIDSEM-SUBMISSION.md). Scripts219–223
prepare, export, upload and verify; the old C comparison is disabled. No form
receipt supplied; C eval.sh pending. Verified A/B code remains unchanged.
Current public eval.sh only accepts WeekNN; the TA explicitly
authorizes verification with8 and submission of those same Week08 URLs. The
proposed Midsem adapter has been removed; eval.sh will remain unchanged.
The requested LaTeX technical reference is AI-generated internal learning
material, **not** the strictly no-AI course report. Do not place it in the
submission GitHub/HF trees or represent paraphrasing it as policy compliance.

**4 October 2026:** [analysis](../../experiments/rounds/r43_accepted_discrete/ANALYSIS.md),
[failure review](../../experiments/rounds/r43_accepted_discrete/FAILURE-REVIEW.md),
[retention/submission inventory](../planning/MIDSEMESTER-STATUS.md).
65 generation runs /19,617 responses /157,654,930 tokens; all14 containers
size-pass, every surviving panel supplied. Final runner cleanup/wall time not
attached, so do not invent117/117 completion timing. No rerun needed for analysis.

Prefer retained **A hidden8**: main230/560 (41.07%), GSM240/800 (30%),
formal82/128; CE217/560, GSM187/800, formal64/128. Main gain inconclusive,
but GSM+6.625pp with50-family interval[+2.625,+10.875]pp. Keep CE alternate.
New A center/code recipes regress; MLP s768 stopped at288, not full768.
Center validation−10.4% but main−33 answers; acceptance isn't correctness.

**B tile**515/560 /84.875% GSM and **KL exchange**510/560 /85.875% GSM
are provisional contenders; Week5 control503/560 /85.375% and best diagnostic.
Tile vs Week5 main+12 is MATH500+13/HMMT−1, not a demonstrated contest gain.
B KL commits70 precision swaps (24 net changed matrices); old CLI zero-code
counter was misleading and is fixed. No new algorithmic frontier proven.

User explicitly pauses research for midsemester: await TA documents before
selecting/preparing/verifying/submitting. Do not build R44 or change prior
uploads. Preserve all R43 packages, sources and evidence. Cleanup:
`python scripts/218_cleanup_midsemester.py`, inspect, then add `--apply`.
It removes only completed R40–43 restores/training state plus package-backed
R42/R43 raw exports; no entire round, source, adapter or package deletion.
Old raw-byte/optimizer resumes may require recomputation; models survive.

## Historical R43 construction

**22 September2026: [R43 ready](../../experiments/rounds/r43_accepted_discrete/ROUND.md).**
Six new treatments /117 stages: A accepted sparse code edits (all/MLP/GDN),
bounded centroid control, and B exact-byte MLP precision exchanges (KL/CE).
192-transaction A pilots precede768-transaction continuations with collapse
gates; no STE masters or new synthetic contrast mix. Independent GSM-Symbolic
base/P2 panel, matched original families with2 seeds;32k TA-style policy,
92% vLLM reservation, current eai unchanged. No result/submission claim.

[All256 audit questions reviewed](../../experiments/rounds/r42_constraint_codes/QUESTION-AUDIT.md):
77 flagged for answer contract/premises/ambiguity/math review;179 unflagged but
not proof-certified. Post-hoc, not blinded. Original R42 scores unchanged.
B whole-weight's audit net−14 over2 seeds becomes−2 on unflagged questions;
12 net losses are on flagged rows. A fixed+constraint still loses12 net there.
This strengthens independent B confirmation, not selective global promotion.

Commands: `./scripts/setup_round43.sh`, then
`./scripts/run_round43.sh 2,3 data/traces.jsonl`. Same command resumes.
Retain R42 packages, budget-option receipts and data until R43 completes.
No new upload or narrative checkpoint. Future submissions use strongest
eligible evidence-backed candidates; old weekly repositories stay frozen.

## Completed R42 review

**22 September2026:** [R42 analysis](../../experiments/rounds/r42_constraint_codes/ANALYSIS.md)
and [failures](../../experiments/rounds/r42_constraint_codes/FAILURE-REVIEW.md) are
logged from all three supplied attachments.121 stages/102.3h,70 generation
runs/19,904 responses/274.00M tokens;4 reused aliases excluded. No rerun needed.
B whole-weight fits1,716,313,745B (11,686,255B spare), main515/560 vs Week5's507;
audit81.25% vs83.98%, dev97/128 vs108. Keep as main-strong challenger, not proven
overall winner (main paired p=.185). Tile-weight508/560,82.23% audit also fits.
All new packages eligible by bytes, none officially smoke-tested/submitted.

A parent222/560 and41.21% audit remains default; hidden8 has215/560 and42.38%.
New fixed+constraint222/560 but36.13% audit; both movable treatments1/560,
validation diverges and output degenerates despite real code changes.
Stop identical long code-update recipe; changed bounded-update research remains
open. Fixed-code losses improve but do not transfer. Audit now DeepMath256,
not previous Omni; numeric labels include yes/no semantic mismatches. Frozen
scores unchanged. See analysis before claiming saturation or new superiority.
The R42 review itself made no narrative checkpoint or upload.
R42 runner removed only its expanded restores/optimizer state; packed artifacts
and evidence retained. The subsequent question audit is explicitly post-hoc;
R43 now builds independent confirmation and loss-accepted optimization.

## Earlier R42 construction and repair (now completed)

**17 September2026: [R42 setup passed; data-stage repair ready](../../experiments/rounds/r42_constraint_codes/ROUND.md).**
Pandu stopped at1/121: only6 fresh numeric Omni questions remained under the
configured exclusions. Before any training, switch confirmation to256 fresh
numeric DeepMath questions reserved before dev/training; exclusions unchanged.
Same-source held-out evaluation, not cross-source Omni transfer. Pull/resume;
no cleanup required. Population provenance is included in the final evidence.
Four A arms cross fixed/persistent assignments with ordinary/verified-constraint
learning,6144 steps in two policy waves. Three B x_gdn derivatives separate
whole-matrix, tile-weight and tile-activation budgeting.121 stages; all final
A endpoints get matched tests, plus the best dev-selected eligible snapshot.
Full-vocabulary TA-style32000, existing eai,92% vLLM memory, physical GPUs as
arguments. Plan3–5 days on two48GB GPUs;350GB temporary disk. Run
`setup_round42.sh`, then `run_round42.sh 2,3 data/traces.jsonl`; resume same
command. Seven substantive arms, not121 algorithms. No new measured frontier,
submission or narrative checkpoint. Official Week5 A0 still needs TA feedback.

**17 September2026:** [R41 analysis](../../experiments/rounds/r41_solution_transfer/ANALYSIS.md)
records91/91 stages in32.8h,53 evaluations/15,708 responses. No rerun needed.
All eight A containers pass864MB; R40 CE232/560 main and55% fresh Omni mean
remains the conservative submission candidate. R41 hidden8 is close231/560,
55.75%, with paired audit gain CI[-4,+5.5]pp, not a new frontier. BF16 teacher
526/560 and93.5% audit rules out A benchmark saturation.

B Week5 protect-down505/560 remains strongest eligible main reference;
new uniform492/balanced498 lose main despite506 hard training IDs and~24%
validation-loss reduction. x_gdn512/560 is68.86MB over TA20%, R34 is42.64MB
over, after exact lossless coding. These are not legal20% reserves yet.
Legacy plain diverse KD36.67% versus CE38.83% and parent22.17% revises the
R40 attribution: fresh-data continuation explains much of the recipe gain.

**User policy:** submit strongest eligible, verified candidates from now on;
no strategic withholding. No uploads or new checkpoint in this review. Frozen
Week5 A/B were graded0/6.4 (public records checked16 September); Itachi tied B.
A zero's cause remains unknown, remarks blank. Exact R41 evidence and failure
excerpts are now received, archived and [reviewed](../../experiments/rounds/r41_solution_transfer/FAILURE-REVIEW.md).
All53 count/taxonomy checks reconcile; nominees confirmed; independent clustered
intervals still cross zero for new arms. R40 CE has272 finished parsed errors
and56 wrong truncations: premise binding/arithmetic is central, not just EOS.
Hidden8/CE oracle union301/560 motivates training-only consolidation, not an
ensemble claim. [Forward strategy](../research/POST-R41-FRONTIER-STRATEGY.md): legal
budgeted x_gdn plus A verified-constraint supervision with movable assignments.
Research proposal only; no new suite or uploads. Existing submissions unchanged.

## Earlier construction note (completed)

**Round 41 built, not run:** [solution transfer suite](../../experiments/rounds/r41_solution_transfer/ROUND.md)
has four A learning arms (solution CE, hidden, relational, longer context) from
R40 solution-CE and two rank-2 B arms from size-compliant Week5 protect-down.
New2048 B acquisition replaces the27-ID treatment; explicit adequacy floors.
All retained/new models receive physical container audits, the missing R40
plain-KD audit is replayed, and dev-frozen nominees face fresh Omni200 with
same-run short2500 BF16 controls.91 stages/up to53 evaluations. Existing eai,
92% vLLM memory, flexible GPUs. Run setup_round41.sh then run_round41.sh.
No submission changes, new measured frontier or narrative checkpoint.

**15 September2026:** [R40 review](../../experiments/rounds/r40_assignment_data_frontier/ROUND.md)
records eight completed training arms,49 evaluations/12,640 responses and214.47M
output tokens; terminal confirms completion. No rerun needed. Fresh numeric
DeepMath audit: solution-CE A38.83%, hidden-KD35.33%, same-run R39 parent22.17%.
Paired question-cluster intervals for gains are[+12.33,+21.00] and[+9.33,+17.00]pp.
Two seeds share300 questions. The R39 Omni audit is not comparable by raw rate.
CE/hidden are provisional A references; CE is not conclusively better than hidden.
No new arm beats the parent's gate; plain diverse KD lacks the causal audit.

CE wrong-truncated responses369→67, but wrong-finished including unparsed98→300
over600 responses. [Failure review](../../experiments/rounds/r40_assignment_data_frontier/FAILURE-REVIEW.md)
finds genuine constraint/independence/label-binding errors plus malformed and
answer-leaking questions. Frozen grades unchanged; excerpts are not full traces.
B uniform75.50%/balanced72.00% versus x_gdn76.67% on matched audit: no new
reserve. Full27/repair28 distinct hard training IDs remain underpowered.

New raw A artifacts~900.75MB and charged B1,857.14MB fit historical research
ceilings, **not current TA864/1728MB**. Final lossless package sizes are unknown.
Next: exact package audit, missing A data-control comparison, independent clean
confirmation, then stronger solution/representation learning—not another
small rank/codec sweep. [Global R1–40 retrospective](../research/POST-R40-GLOBAL-RETROSPECTIVE.md)
and [updated shortlist](../planning/CANDIDATE-SHORTLIST.md) record what is open.
No narrative checkpoint built in this review. All supplied R40 files are
logged; no additional file required for the main conclusion.

Week5 R39 long-KD / budget protect-down remain HF-uploaded and official sample
verified, ready for the owner; form submission not confirmed. Existing
submission repositories/models were not changed. Retain packed R40 A models
and small B adapters, not redundant BF16 restores.

## Historical updates (superseded where noted above)

**13 September update:** R39 raw metrics and failure excerpts arrived;
[response-level review](../../experiments/rounds/r39_horizon_residual/FAILURE-REVIEW.md)
records question-clustered A gain+6.33pp (95% percentile interval+3.50 to+9.33),
but finished wrong answers37→72. Constraint loss, object-counting mistakes and
unjustified permutation assumptions motivate more than termination training.
No scores/submissions changed. **[Round 40 built](../../experiments/rounds/r40_assignment_data_frontier/ROUND.md)**:
five A arms (repeat/diverse KD, normalized-hidden KD, rotating global-layer QAT,
diverse answer CE), three independent B full/repair pool/sampling arms;78 stages,
up to49 evaluations, fresh numeric DeepMath audit with same-run references.
Use `./scripts/setup_round40.sh` then `./scripts/run_round40.sh 2,3 data/traces.jsonl`.
Plan2–3 days on two48GB GPUs,92% vLLM memory. Finished-run cleanup removes only
R40 expanded restores/optimizer intermediates, retaining packed models/adapters.
No automatic narrative checkpoint. The historical aggregate handoff below asked
for files that are now received; do not ask for those files again.

**12 September:** [R39 reviewed analysis](../../experiments/rounds/r39_horizon_residual/ROUND.md)
and [numerical record](../../experiments/rounds/r39_horizon_residual/reviewed-evidence.json).
All55 stages accounted for:48 done,6 intentional repair skips,1 cleanup;30.8h.
Long-KD A fits at900,750,143 bytes and wins67/68 versus parent50/47 out of300
on the same fresh numeric audit, net+17/+21 (paired p=.004551/.000753).
Mean22.50% versus16.17%; two seeds share300 questions, not600 independent
questions. Adopt a provisional numeric-audit A reference, not a universal
frontier or submission-ready model. Gate24 versus12; exposed dev7 versus9.
Answer CE retains a useful14/100 dev trade-off; residual costs18.48MB extra
tensor payload without improving its matched CE arm. Horizon alone is not
isolated by the parent comparison; short continued KD also improves gate.

B full-solution rank8 fits at1,857,143,781 charged bytes and gains6/8 numeric
audit answers, but loses5 main and4 Qwen answers to x_gdn. Keep as a trial
contender, not the new reserve. x_gdn remains the neutral/hard-math reference;
R34 remains the secondary-policy reference. Repair contrast never trained:
only20 complete matched pairs. Full training contains16 hard examples and512
correct anchors; the matching/16k filters bottleneck our own acquisition.
Do not call adequately populated failure learning tested or exhausted.

Next request is `runtime/evidence.json` and `runtime/failure-examples.json`
from R39 for per-ID cross-seed flips and mathematical failures. Aggregate
logging is complete; no rerun required. No R40, submission, scoring change or
narrative checkpoint is authorized by this review. Updated
[shortlist](../planning/CANDIDATE-SHORTLIST.md):15 B watchlist entries,9 A endpoints,
15 historical C designs. Packed R39 candidates should be retained; reproducible
R39 restores were removed by the completed runner.

## Historical R38 handoff and R39 construction (superseded by review above)

**Next suite built:** [Round 39](../../experiments/rounds/r39_horizon_residual/ROUND.md),
55 stages, four warm-start A arms and up to two matched B arms. Tests longer
contexts, verified completion supervision and physically charged rank16 GDN
capacity; expands later-prefix teacher attempts and preserves useful anchors.
Read-only verifier flags do not change scores. Fresh numeric-answer audit is
a narrower population, evaluated against same-run controls. No results yet.
Run `./scripts/setup_round39.sh`, then `./scripts/run_round39.sh 2,3 data/traces.jsonl`.
Do not delete R38 physical A or exact source rollouts; these are reused inputs.

**10 September result:** [Round 38](../../experiments/rounds/r38_learned_representation/ROUND.md)
completed at 16.6 displayed hours, 38 done/25 explicitly skipped stages and
5,308 responses. Direct A fits at **900,750,531 bytes** and scores **13/100
gate, 29/300 new Omni audit**. Retain as weak nonzero feasibility, not a
competitive submission. Cold/local/progressive did not reach the audit;
local/global 1→2/24 is not a causal global-KL demonstration. Direct audit
truncates 252/300. Both learned arms completed 12,288 group updates plus 256
global codebook steps; exact group repack is zero. The remaining restriction
is 1,536-token prefix training versus ~30k free generation. Progressive gets
only one final-rate sweep and reinitializes centers when reducing precision.

Existing **x_gdn confirms its neutral-T1 hard-math gain** on new Omni audit:
138/300 and 135/300 versus R34 120/300 and 117/300, +18 at each seed. Main neutral
is 504 vs 486/560; Qwen policy still favors R34 517 vs 511/560. Use x_gdn as the
neutral-policy reference, keep R34 for the trade-off. This is an existing
R36 crossover, not a newly invented quantizer. Both seeds share 300 questions;
TA top-p/top-k/penalties remain unconfirmed. Lexical exclusion does not
certify pretraining-clean evaluation.

B repair **did not train**: 204 failed/unfinished rollouts yield only 36 matched
teacher repairs versus 128 required. Eighteen anchors are a selected cap, not
an absence of correct examples. The assembler would leave 20 repair training
problems after validation. Inspect per-cut yield before more training; this
is underpowered acquisition, not a negative test of prefix repair.

[Reviewed evidence](../../experiments/rounds/r38_learned_representation/reviewed-evidence.json)
is lookup-indexed without server-file collisions. The subsequently supplied
[failure excerpts](../../experiments/rounds/r38_learned_representation/FAILURE-REVIEW.md)
reveal genuine constraint loss (A alters a recurrence; B swaps polygon vertices),
but also verifier false negatives and malformed prompts. Frozen scores remain
unchanged; selected excerpts cannot establish their prevalence or corrected
rankings. Audit grading and repair-label rejection before simply scaling data.
Direct A has 247 wrong truncated, five correct truncated and 24/48 correct
finished audit responses. Full trajectories/teacher-attempt details remain absent.

Maintain the [candidate shortlist](../planning/CANDIDATE-SHORTLIST.md) **after every
round**: 15 B watchlist models, five current A endpoints and 15 historical C
designs, with policies/benchmarks and submission history separated. Preserve
x_gdn/R34 as research reserves; optional close-competitor trials require the
user's selection and physical artifact checks. No C run, new submission or
narrative checkpoint. Next: constraint-aware longer-horizon A learning and
properly verified, adequately populated B repair, not another local-loss sweep.

## Historical Round 38 construction context

**Before results:** [Round 38](../../experiments/rounds/r38_learned_representation/ROUND.md)
was built, not run. Its primary work is full-weight/centroid learning over native
four-layer Qwen groups: matched direct versus progressive precision, followed
by a whole-model codebook-KL pass. Local and global artifacts are evaluated
separately. Final A ceiling is 931,982,809 bytes; old 840 MB rejections are
historical constraints, not the current definition.

B starts from x_gdn, draws 1,024 new hard DeepMath problems, and compares
same-teacher full solutions with verified exact-prefix continuations. At least
128 distinct matched repairs are required. R34/x_gdn plus a pre-nominated
learned arm receive a newly frozen Omni-MATH-2 audit. No new C sweep, automatic
submission or narrative checkpoint. [Research](../research/ROUND38-LEARNED-REPRESENTATION.md)
distinguishes prior art, implementation and unresolved hypotheses. Run
`./scripts/run_round38.sh 2,3 data/traces.jsonl` after setup in the existing eai
environment. Runtime files stay under ignored R38 paths. Real tiny-Qwen CPU
gradients/codec checks pass; no full-4B CUDA training result exists yet.

## Retained Round 37 result

**9 September result:** R37 completed 109/109 stages and 11,976 responses.
`x_gdn` (the retained R36 GDN-only AutoRound/R34 crossover) improves neutral-T1
main accuracy 480->504/560 and hard RIMO by +27/+16 per seed; contest63 by
+6/+4. Mean gains are +9.15 and +7.94 percentage points, with positive
question-clustered intervals on both previously exposed populations. This is
a useful policy-conditional frontier challenger, not a novel HART algorithm.
Keep x_gdn alongside R34; do not describe the whole round as no improvement.

The frozen all-policy rule nevertheless rejects x_gdn: Qwen main is 510/560
against R34 520, two answers below the required minimum 512. The nominated
gdn_state_r16 loses 23/12 RIMO answers. Preserve the formal no-promotion
decision and the separate empirical x_gdn gain, rather than changing the rule
after the audit. The neutral policy is a proxy; TA top-p/top-k/penalties remain
unknown. No submission or narrative checkpoint was created.

All six recovery arms trained, but only nine distinct failed training examples
were available against 247 anchors. The intended failure-recovery experiment
was underpowered; tiny validation gains and surviving BF16 updates did not
translate into a hard frontier. Do not repeat the same objective/rank sweep.
Generic LZMA saves only 3.98 MB and is not promoted. Next research prioritizes
A and B: progressive learned compression for A, verified failure-prefix repair
for B, and targeted sealed confirmation of x_gdn/R34. C is a retained reference.

[Full analysis](../../experiments/rounds/r37_hart_checkpoint/ROUND.md) and
[reviewed numerical evidence](../../experiments/rounds/r37_hart_checkpoint/reviewed-evidence.json)
include all printed curves and generation summaries. Raw generations remain
on Pandu; no local inspection of individual mathematical mistakes is claimed.

## Historical construction context (before R37 completed)

Round 37 revision 2 reached 3/109 stages on Pandu, then rejected a long-context
cached-replay mismatch before rollouts. A full-sequence replay fallback now
avoids that cache split without relaxing the parity threshold; training uses
gradient checkpointing and full-prefix gradients in this explicitly reported
mode. No experiment result has arrived. Its 109 resumable stages use six full-prefix late-trajectory recovery
arms, exact physical Bucket-B charging, two T1 policies, hard-dev selection and
two-seed post-nomination RIMO/contest audits. `x_gdn` is eligible for nomination.
The [construction audit](../research/ROUND37-CONSTRUCTION-AUDIT-2026-09-07.md)
reproduced and fixed a native recurrent-cache backward error, preserved exact
rollout/stopping IDs, repaired data/control confounds, and added step-zero plus
BF16-merge validation. Original R37 outputs remain untouched; revised machine
outputs live under `revision2` subdirectories. Previously exposed hard IDs are
not called fresh holdouts. No result or
Checkpoint 18 exists; per the latest user instruction, the next narrative
checkpoint waits for a new frontier, not merely a completed round. See the
[Round-37 design](../../experiments/rounds/r37_hart_checkpoint/ROUND.md).

The 3 September post-R36 audit concludes that the explored local/PTQ basin is
saturated, not that the global compression problem is solved. Plain ZIP is
already represented by the zlib-compressed `.ptz` path; Round 29 also showed
that order-0 tile-rANS is 1.025 MB larger. Only semantic-context entropy coding
reopens lossless compression. The next main research ladder is canonical
one-layer-lookahead QAT, native GDN state-transition lookahead, then the HART-Q
trajectory-hazard hypothesis under the exact TA temperature-one/32k policy.
The ranked gates and honest published-method comparison are in
[the frontier audit](../research/POST-R36-FRONTIER-AUDIT-2026-09-03.md).

R34 cannot honestly be called better than every published method because no
matched public Qwen3.5-4B 20%-checkpoint math evaluation was found. It remains
the project frontier and beats the tested local ParoQuant port; the course
leaderboard lead is separate external evidence.

Round 36 completed all 94 stages in 48.1 hours. Its composite nominated the
early-layer R34/AutoRound graft, `x_early`, after a 493/560 versus 491/560
neutral-T1 result. Fresh RIMO-N335 reversed that result decisively: 129/335
versus R34's 149/335, with 19 candidate-only and 39 R34-only answers
(`p=.01193`). Historical contest63 also favored R34 28/63 to 23/63. No
Round-36 artifact is promoted; [Checkpoint 17](../checkpoints/CHECKPOINT-17.md)
freezes the result.

The failure is chiefly termination. `x_early` truncated 181/335 fresh answers
versus R34's 152 while remaining slightly better conditional on finishing.
AutoRound-200 scored 146/335. Qwen-card sampling roughly halved truncation on
the reused set relative to neutral T1, so undisclosed sampling knobs remain
material. `x_gdn` remains an honest narrow open question: it was the strongest
neutral-T1 graft at 498/560 with 41 truncations, but the frozen composite chose
`x_early`, and only the nominee received the fresh audit.

Round 35 completed all 56 stages in 9h45m. R34 replayed exactly at 507/560.
AutoRound-200 was the reused-set nominee at 510/560, but scored 260/280 versus
R34's 261/280 on confirmation and 30/60 versus 34/60 on hard65. It is not a
frontier. All paired-state residuals regress; paired/tail losses are significant.

**Retained best: `mlp4_v24k`, 507/560 vs R13 493/560; hard 65k 34/60 vs 29/60.**
The artifact is 1,776,135,539 bytes, under the explicit resolved-weight B ceiling
but 93,735,539 over the historical one. R35 adds confirmation: R34 beats R13 by
8/280 and reduces truncation from 9 to 3, directionally corroborating the main
and hard65 gains without making any individual paired comparison significant.
R13 and the existing C artifact remain retained controls.

**Round 36 is complete:** [design and final analysis](../../experiments/rounds/r36_policy_architecture_frontier/ROUND.md).
Its archive preserves all supplied aggregate metrics, failure counts, paired
statistics and provenance. Raw generations remain on Pandu; the local archive
does not pretend to contain raw response-level evidence that was not pasted.

A factual briefing for someone picking this up cold. Checkpoints 7–17 cover
Rounds 19–36. Round 27's immutable reset and Rounds 28–36's evidence
are in their respective `archived-summary.json` files. Earlier checkpoint
documents remain frozen historical snapshots.

Round 30 completed all 63 stages in 15h33m with no diagnostics and moved no
frontier. Its exact-code KL, mixed and geometry arms select step zero. The
continuous-JSD arm moves 3.40% of stored codes and improves held-out teacher
loss 37.3%, but pooled n=560 accuracy is only 926/1120 (`.8268`), below the
unrecovered width control's 937/1120 (`.8366`) and R13's 965/1120 (`.8616`).
The experiment therefore closes the bounded structured-subnet recovery family
and establishes that the current offline teacher proxy is not sufficient for
model selection. Exact evidence and interpretation are in
`checkpoints/CHECKPOINT-12.md` and
`../experiments/rounds/r30_structured_recovery/archived-summary.json`.

Submission links, hashes and decisions are frozen in
[WEEKLY-CHECKPOINT-1.md](../weekly/WEEKLY-CHECKPOINT-1.md) and
[WEEKLY-CHECKPOINT-2.md](../weekly/WEEKLY-CHECKPOINT-2.md).

---

## 1. Task and constraints

Compress `Qwen/Qwen3.5-4B` for a hidden math benchmark. Accuracy is ranked
independently inside three size bands, with no reward for being below a ceiling:

| Bucket | Round-34 resolved-weight ceiling | current state |
|---|--:|---|
| A | 931,982,809 bytes | R38 direct 900.751 MB; 13/100 gate, 29/300 Omni audit; weak feasibility |
| B | 1,863,965,619 bytes | x_gdn neutral-T1 reference: R38 504/560, Omni 45.5% mean; R34 Qwen-policy reference; R13 smaller fallback |
| C | 3,727,931,238 bytes | R18 tail artifact **.916 frozen R27** (`.946` historical); Week-2 submitted |

The final TA clarification allowed any or all targets, with one Track 1 and one
Track 2 model of the same target per form response. Week 1 submitted physical
B/20% and C/40% artifacts to both tracks. Lower targets have an undisclosed
point advantage; official evaluation will determine how it trades against
accuracy. A is active again after R38's nonzero but heavily truncated result.

Retraining and custom compression/decompression are allowed. The TA confirmed
official evaluation uses thinking mode, temperature 1, a 32,768-token cap and
accuracy. Our submitted script's higher configurable default does not change
their override. Round 27 resolved the byte counts: text-only is 8,412,000,000
bytes, HF BF16 weight files are 9,319,828,096 bytes, and all repository files
total 9,342,907,469 bytes. Round 34 explicitly uses the stricter HF weight-file
reading of “original checkpoint”: floor(20% × 9,319,828,096) = 1,863,965,619
bytes. This is a documented accounting interpretation, not a claim of official
acceptance. Historical ceilings and submission freezes are unchanged.

Hardware is `pandu` with 4 × RTX 6000 Ada 48 GB, normally using physical GPUs
2 and 3 for data-parallel evaluation. A100-80GB is reserved for work that truly
needs it. Code is edited locally, pushed to GitHub, then pulled on the server.

Round 28 is complete: 92/92 stages in 7h57m on two GPUs. Eight QAD artifacts
were physically packed and evaluated, but no frontier moved. All four global
arms retained step zero—zero changed deployed codes and unchanged held-out
JSD. Repeated n=560 means are R13 `.8714`, global Fourier `.8598`, and global
confidence-Fourier `.8688`; R13 remains the Bucket-B research control. Four
breadth screens earn exact physical promotion: ASTC 6×6, coupled structured
pruning, SLiM 2:4 plus correction, and tile entropy. The formal freeze is
`checkpoints/CHECKPOINT-10.md`.

Round 29 then physicalized that queue and added one adaptive-sparsity family.
It completed 78/78 stages in 12h58m on one RTX 6000 Ada with no diagnostics.
The repeated checkpoint is R13 968/1120 (`.8643`), ASTC-20 966/1120 (`.8625`),
and width-7296 918/1120 (`.8196`). Whole-MLP SLiM/PATCH variants fail the n=30
coherence gate; exact tile-rANS round-trips but is 1,025,138 bytes larger than
zlib. R13 remains the Bucket-B research control. Coupled width pruning is the
only earned precursor: it stays coherent and frees 88.7 MB, so a later return
must add behavioral distillation rather than tune widths. Exact decisions are
frozen in `checkpoints/CHECKPOINT-11.md` and evidence is archived beside the
round design.

Round 30 tests the only earned depth continuation. All five recovered width
artifacts fit. Three exact-code arms make no selected physical move;
progressive recovery moves codes without improving its held-out objective;
continuous JSD decisively improves the proxy but loses 11 answers to the
unrecovered width model and 39 to R13 over 1,120 repeated rows. R13 remains the
robust B control. A future behavioral-training return must change the signal to
student-visited long-horizon trajectories rather than retune this offline
KL/JSD formulation.

Round 31 implements that return without discarding the robust base and
completed 83/83 stages in 7h23m. Identity-teacher on-policy GKD scored 984/1120
(`.8786`) against the same-run R13 control's 960/1120 (`.8571`), with positive
movement in both 560-problem replicates. It was the first provisional generation
signal from the changed-signal program, subsequently weakened by Rounds 32–33.
It was a provisional matched
frontier, not a robust replacement: R13 retains the historical `.880`
control, and the 65k diagnostic favored R13 25/60 to 23/60. Difficulty-adaptive
selection won n=30 but regressed to 950/1120; concise conditioning, JSD,
response-hidden alignment, and refresh also failed promotion. Exact decisions
are frozen in `checkpoints/CHECKPOINT-13.md` and
`../experiments/rounds/r31_onpolicy_frontier/archived-summary.json`.

Round 32 completed 91/91 stages in 11h13m. The exact replication and frozen
Round-31 identity adapter both score 972/1120 (`.8679`), versus R13 at 966/1120
(`.8625`). Replication's 59 candidate-only versus 53 control-only answers are
not significant (`p=.6368`), and it has exactly 53/53 flips against frozen R31.
All-685 scaling scores 970/1120; IW, late-prefix, FiRe, rescue and refresh do not
move the frontier. Checkpoint 14 freezes the result.

The main technical finding is a policy/horizon mismatch. Training sees at most
the first 3,072 response tokens from temperature-one 8k rollouts; deployment is
greedy plus rp1.20 at 32k–65k. Raw inspection now confirms both near-perfect
repetition loops and stable confidently wrong reasoning. It also exposes 54–62
correctness flips per 560 examples between nominally greedy invocations. Round
33 audited this invocation instability before testing deployment-matched
outcome-preference training. Full evidence is in
`../experiments/rounds/r32_reliability_opd/ROUND.md` and
`checkpoints/CHECKPOINT-14.md`.

Round 33 completed 89/89 stages in 14h06m with no diagnostics. Default
same-seed replay matched 0/100 responses and flipped 18 answers. Disabling V1
multiprocessing matched 100/100 exactly, including a changed seed at
temperature zero. Eager remained non-exact; serialization was exact but slow.
The future protocol is single-process, non-eager greedy evaluation, with one
generation per example and paired comparisons rather than seed
pseudoreplication.

R13 scored 493/560, frozen R31 484/560, and the selected unlikelihood artifact
485/560. The selected artifact also lost the 65k hard set 25/60 to R13's
29/60. R13 remains the incumbent, and R31's provisional improvement is not
robust. More importantly, only 33 unique failed trajectories were collected;
the 48-example validation request held out 32, leaving one training pair in
each pure preference arm. Different seeds changed that sole pair, and the
8k prefix crop missed true 32k loop tails. This invalidates a broad negative
conclusion about SimPO, anchoring or unlikelihood. The exact artifacts are
rejected; the larger-population, true-tail learning lane stays open. See
`checkpoints/CHECKPOINT-15.md` and
`../experiments/rounds/r33_outcome_preference/archived-summary.json`.

Week 3 was skipped because there was no new robust submission. Round 34
reinvested capacity under the resolved-weight interpretation. All eight arms
fit and matched the exact GPTQ layout. Uniform MLP4/embedding4/vocab24k won,
but those three simultaneous changes confound pure precision attribution.
Activation top64 scored 501/560, Fisher top64 500/560, Fisher top72 493/560;
extra attention precision and BF16 embeddings lost the gate. The stronger
candidate produces 13.61% fewer tokens and reduces truncations 29→16; source
gains are MATH +10, AIME +3, HMMT +1. Finished-wrong totals barely change
(38→37). No new SFT or adapter training occurred. The module-moment rankings
remain ScaleBITS-inspired, not a faithful implementation.

Next: confirm the frozen candidate independently, preserve the smaller fallback,
and only then test fixed MLP4 with 24k/30k vocabulary × W4/W8 embeddings under
the physical ceiling. The winner has 87.83 MB headroom; feasibility of each
combination must be measured. No same-map Fisher top-k sweep is justified.
The larger-population true-tail learning lane remains open. See
`../experiments/rounds/r34_resolved_precision/ROUND.md` and
`research/WEEK4-FRONTIER-SURVEY-2026-08-31.md`.

The Round-33 raw report can be regenerated on the server with:

```bash
cd ~/projects/eai-math-kislay
git pull
conda activate eai
unset CUDA_VISIBLE_DEVICES
python scripts/131_collect_round33.py
```

The report is distilled into Checkpoint 15. Do not mistake its one-pair arms
for a powered test of preference learning or its repeated greedy rows for
independent samples.

---

## 2. Model and evaluation facts

The text model has 4,205,751,296 parameters: 53.9% MLP, 24.0% Gated DeltaNet,
15.1% tied embedding/head, and 7.0% full attention. There are 32 decoder layers:
24 GDN and 8 full-attention layers. The tied vocabulary has 248,320 rows.

Evaluation is generation-based. R36–38 use thinking, temperature 1 and 32k with
explicit neutral/Qwen policies. Earlier greedy/rp1.20 results remain
historical and are not directly comparable. Legacy tier contents:

| tier | contents | n |
|---|---|--:|
| gate | hard MATH-500 | 100 |
| checkpoint | MATH-500 + AIME25 + HMMT Feb25 | 560 |
| legacy holdout development | AIME26 + HMMT Feb26 | 63 |

The Week-1 C candidate is frozen as R14 `short_c_block64_activation`; the B
candidate is R13 `short_b_m3l4a8e8_body_token_zlib`. The repository contains a real flat-payload
block-adaptive packer/decompressor, a resumable weekly runner, a paired evidence
collector, and a generator for the prescribed private CS6013 submission tree.
The full weekly runner finished on Pandu, including physical size, restoration,
n=560 evaluation, and the selected C holdout.

The first physical run measured 3,350,387,629 on-disk bytes and 3,349,966,080
tensor bytes, SHA256 `662c5d2d170b18e23297b27fc0099831f1dcce1c836109d0e5d45dd85ff37d09`.
The restored model scored .980 gate and .914 checkpoint. It stopped before
holdout because historical Round-14 raw generations had been cleaned, not due
to a model/evaluation failure. The resumed runner accepts the authoritative
physical n=560 result and proceeds to the sealed holdout.

The resumed run completed the sealed holdout at .540 (34/63): AIME26=.667 and
HMMT Feb26=.424, with .317 truncation and .791 accuracy among finished rows.
All four prescribed GitHub folders and public Hugging Face repositories are
live, and the user confirmed both 20% and 40% form responses were submitted on
August 14. Official acceptance/accuracy is pending. Exact URLs, artifact hashes,
and the clean-room C40 restore record are in `weekly/WEEKLY-CHECKPOINT-1.md`.

Track accuracy, parse rate, truncation, generated tokens, and accuracy when
finished. Round 33 fixes invocation drift with
`VLLM_ENABLE_V1_MULTIPROCESSING=0`; temperature-zero seed changes are not
independent replications. The n=100 gate still has subset-selection uncertainty,
so n=560 and paired flips decide small differences.

The BF16 reference is 0.940 at repetition penalty 1.20. rp=1.20 is also final
for physical Bucket B. Increasing to 1.25 can lower truncation while sharply
damaging completed answers.

---

## 3. Current candidates

Round 27 remains the immutable cross-model reference: BF16/R13-B/R18-B/R18-C
score `.943/.880/.852/.916`. Round 28 adds one authoritative same-invocation B
replication: identical R13 runs score `.882/.861`, while two step-zero global
QAD artifacts produce different outputs and lower repeated means. Round 29
adds another: R13 scores `.863/.866` and defeats ASTC-20 `.857/.868` in pooled
accuracy, parse, and termination. Small B improvements cannot be selected from
one n=30/n=100 maximum. R13 is the robust B control and R18 C the stable C
control. Round 33 confirms R13 at 493/560 under exact replay and rejects every
new adapter; Round 34 changes the explicit physical budget, not those retained
weights. The detailed
Round-13–18 narrative below is preserved as mechanism and submission history;
its provisional-frontier language is superseded by the reset and replication.

### Bucket C

Round 15 independently repeated the short2500 row-block-64 allocator. Seeds
1501 and 1502 score **.930/.927 at n=560**, bracketing Round 14's .929 and
confirming that the mechanism is not a one-sample accident. Equal-mean
consensus scored .920, block32 and block128 .918, and boundary blend .912.
More calibration moments and finer/coarser allocation were not better under
the tested estimator.

Round 16 closes the expanded/physical distinction. Seed 1501 scores **.932**
after physical packing and restoration, at 3,350,409,198 bytes, and is now the
C frontier. The matched power-of-two scale codec scores .923. Raw wins 16
paired examples versus 11 for normalization (p=.442), while maximum reported
scale-storage error is identical; normalization is closed.

Round 17 does not advance it. Activation-3359=.909, Fisher-3350=.912,
Fisher-3359=.925, and tempered-Fisher-3359=.921. The capacity-only activation
row is significantly worse than Round 16 (p=.035); the closest Fisher row is
statistically tied but lower (p=.585). This closes fresh global reallocation as
a way to spend C's last bytes. A later enhancement must keep the Round-16
allocation immutable and add only nested upgrades or a charged residual.

Round 18 validates that exact constraint. Answer-tail Fisher upgrades only 212
blocks / 36,012,032 weights from 6→8 bits and reaches **.946** at
3,359,426,040 bytes. Activation, weight error and full-completion Fisher reach
.909/.911/.925 despite virtually identical byte budgets. Full and tail Fisher
share 173 upgrades (Jaccard .684), so tail-specific placement—not total bits—is
the useful signal. Against Round 16, tail has 17 new-only versus 9 old-only
answers (p=.169). It is the provisional physical C frontier pending replication.
The accuracy gain tracks truncation `.050→.036`; `acc|finished` stays `.981`.

### Bucket B

Round 13 supersedes the B0/B2/Round-12 plateau. Short2500 plus GPTQ W3 MLP/W4
GDN/W8 full attention, 30k rows, the 701,760-byte token predictor and physical
zlib coding scores **.879 at n=560** in 1,626,481,790 bytes. It parses .970 and
truncates only .037. Historical rows:

| candidate | rows | artifact bytes | margin | gate | n=560 |
|---|--:|--:|--:|--:|--:|
| B0/B1 | 30k | 1,664,388,274–1,664,393,290 | ~18 MB | 0.780–0.800 | 0.786 |
| B2 | 36k | 1,680,036,274 | 2.364 MB | **0.810** | **0.787** |

B2 and B0/B1 are historical fallbacks. Exact zlib audit of the Round-12 B stream
saves about 101.18 MB, which Round 13 now physically reinvests.

Round 15's four hard-target recovery profiles all lost. Round 16 resolves the
confound: unchanged seed1505 scores `.870` versus seed0 `.857`, so seed1505 is
not harmful. The adapted BF16 diagnostic reaches `.879`, then falls to `.841`
after seed-0 GPTQ. Paired flips are 42 pre-GPTQ-only versus 21 physical-only
(p=.011). Close merge-then-re-GPTQ recovery. The retained Round-13 `.879`
artifact remains canonical because independently rebuilding short2500 did not
reproduce the exact learned source.

Round 18 avoids that failed projection step. Four rank-8 adapters train directly
on a fresh restore of the canonical artifact, remain unmerged in the charged
representation, and are merged only by the reconstruction path. Hard CE, KL,
mixed CE/KL and grouped JSD score `.850/.879/.887/.896`. JSD is the provisional
physical B frontier at 1,657,231,034 charged bytes (33 new-only versus 23
old-only, p=.229). Hard CE significantly regresses (p=.044), KL ties, and mixed
sits between: preserving the teacher distribution is the measured mechanism.
All soft-objective losses bottom around step 22 but the final step was stored;
best-checkpoint retention is the immediate depth follow-up.

### Bucket A

No candidate. A zero-accuracy object is not a frontier merely because it fits.
Round 18 does, however, satisfy the transfer gate that had paused A: grouped
JSD improves a physically quantized source. The next A premise is one global
JSD-trained coherent 2-bit control, promoted toward mixed 1/2-bit only after it
answers at least one n=12 problem correctly.

---

## 4. Results that constrain future work

1. Exact `m3l3a8e8` scores **0.000 RTN → 0.860 GPTQ**. Quantizer choice, not
   nominal bits, caused the original 3-bit cliff.
2. Physical B scores 0.786–0.787 at n=560 with `acc|finished` 0.957–0.971.
   Its remaining loss is again mostly termination.
3. 30k → 36k rows costs 15.648 MB, covers ten more of 660 prompts completely,
   and changes n=560 accuracy by only 0.001. More rows are not a primary lever.
4. rp above 1.20 is harmful. At B2, rp=1.25 changes truncation 0.18 → 0.14 but
   `acc|finished` 0.988 → 0.860.
5. Hard MLP sharing scores zero at BF16 for factors 2 and 4.
6. Shared anchors plus rank-16/32/64 follower deltas also score zero. Even
   factor 2/rank 64 finishes 43% and answers none correctly; factor 8 truncates
   every problem at every tested rank.
7. The 685 verified shortest-correct traces contain about 3.41M tokens and are
   available for calibration and a first adapter pilot.
8. Short2500 improves both viable bands: B .787→.834 and C .905→.916 at n=560.
9. Round-12 zlib savings are ~101.18 MB; predictive token fill beats zero by .020.
10. All Round-12 A learned-prior, recovery, and Hadamard rows remain zero/zero-parse.
11. Round-13 activation allocation beats weight allocation only on short2500:
    .923 vs .914; on original Qwen it loses .902 vs .907.
12. Physical zlib savings rise to 164.46 MB for W3/W4/W8, funding B=.879.
13. Activation-weighted ternary, sigma-delta and rank-4/rank-8 residual A all
    fail the n=12 coherence gate; training-free A representation search is closed.
14. Round-14 block-64 allocation raises C .923→.929; block16/block4 regress,
    so sensitivity estimates become noisy or fragmented at very fine granularity.
15. More B input rows and W9 attention do not beat .879; W10/W11 and 100k-W3
    exceed the physical ceiling. Capacity-only B refinement is closed.
16. Learned GSQ four-level weights regain partial coherence (parse .583), but
    remain 0/12 and 195 MB outside A; in-band ternary/binary remain zero-parse.

---

## 5. Closed paths

- RTN below 4 bits as evidence about architectural viability.
- Group size 64.
- Repetition penalties above ~1.20.
- Constant omitted-row reconstruction.
- More vocabulary rows as the main B improvement.
- Any training-free hard MLP sharing.
- Any training-free anchor-plus-low-rank MLP sharing, including larger rank.
- Structural depth pruning for long-CoT math.
- Balanced6000 as the learned source for B/C.
- Fixed Hadamard coefficient coding.
- Exact SwiGLU gauge balancing as an accuracy improvement.
- Ordinary MLP-only LoRA recovery from the compact A reconstruction.

These may be revisited only if a materially different mechanism changes the
premise—for example progressive training plus neuron alignment is not the same
experiment as raw sharing.

---

## 6. Rounds 11–14 are complete; global distillation is next

Round 11 deliberately paused B optimization and ran an extensive A funnel:

1. calibrated MLP-only and full-body 2-bit GPTQ controls;
2. three sub-840 MB ternary/component-allocation models;
3. two binary-plus-exact-sparse-residual models;
4. five 1.0–1.5-bit residual vector-codebook models;
5. automatic n=12 → 30 → 100 → 560 promotion based on generation accuracy,
   parse, truncation, and accuracy when finished.

Outcome: all 12 candidates stopped at n=12. Both GPTQ controls scored 0/12 and
all ten nominal A representations scored 0/12 with zero parseable answers.
`vq15_uniform` nevertheless finished 11/12 and `vq1_mlp_protect_gdn` finished
7/12, proving the failure is damaged reasoning rather than termination. The
original A checkpoints retained uncharged input rows, but that only made these
negative screens more generous. Training-free A is closed.

The round also fetched one pinned official GSQ revision and smoke-tested its dense
Qwen3.5 wrapper and binary/ternary primitives in the current environment. It
does not install GSQ or replace Torch/vLLM. The audit passed at commit
`03fc16484c36`; full learned-grid integration remains available after the
cheaper charged recovery test.

The full design, storage arithmetic, thresholds, and research sources are in
`experiments/rounds/r11_extensive_a/ROUND.md`.

Round 12 then found a real cross-band learning gain. The short2500 source raises
`m5l6a8e4` C from .905 to .916 and physical token-filled B from .787 to .834 on
n=560. The 701,760-byte token predictor adds two points over zero fill on the
same B weights. Balanced6000, Paro, Hadamard and gauge controls do not beat the
winning paths. Every A row—including post-projection LoRA recovery—remains zero
accuracy and zero parse at n=12. Zlib audit savings are about 101.18 MB.
Full evidence: `experiments/rounds/r12_learned_cross_band/ROUND.md`.

Round 13 then raised C to .923 with short-source activation allocation and B to
.879 with a physical W3/W4/W8 entropy-coded artifact. Round 14 refined C to
.929 at row block 64, and Round 15 independently reproduced it at .930/.927.
Round 15 rejected raw sensitivity consensus, boundary blending, and every
hard-target B recovery artifact. Round 16 promoted raw physical C to .932,
rejected power-of-two scale normalization, and traced B's loss to re-GPTQ rather
than calibration seed. The durable mechanism-by-mechanism audit is
`research/TECHNIQUE-RETROSPECTIVE.md`.

If A is revisited, its next premise is global reasoning-aware quantization. First recover
nonzero correctness in the out-of-band four-level GSQ control using token- or
sequence-level BF16-teacher distillation on verified math traces. Only after it
passes n=12 should the least-sensitive blocks be annealed to binary. The
measured representation endpoints permit roughly 56% four-level blocks under
840 MB before exact scale/metadata accounting. If the control still scores
zero, stop scalar-grid work and move to an architecture-changing learned
codebook or progressively trained alignment mechanism.

Week-1 submission work is closed. Do not modify the submitted folders except
for a genuinely necessary evaluator fix, and record any such correction.
Rounds 15 and 16 are complete. Round 15 established robustness and the B
confound; Round 16 resolved it and promoted physical C. Detailed evidence is
in `experiments/rounds/r15_reasoning_aware/ROUND.md` and
`experiments/rounds/r16_physical_causal/ROUND.md`.

`PLAN.md` is the live strategy document. `experiments/rounds/<round>/ROUND.md`
holds per-round evidence. `experiments/records/*.json` is the durable result
ledger. Generated `RESULTS.md` and `EXPERIMENTS.md` are gitignored.
Before designing any new round, run
`python scripts/experiment_lookup.py "<mechanism>"`; it searches the ledger,
both maintained decision trees, round archives, round briefs, and checkpoints.
A closed match needs an explicit changed premise and reopen condition.

---

## 7. Operational state

Keep both compressed Week-1 artifacts, the selected C/B source checkpoints,
the Round-15 seed1501 allocation/sensitivity state, and the short2500 source.
Expanded restores, diagnostics, and losing artifacts are reproducible.
Audit with `python scripts/41_cleanup_checkpoints.py --post-submission` before
applying that script's exact allow-list.

From Round 15 onward, logs live under each round's `logs/` directory and new
checkpoints use `checkpoints/rNN/` subdirectories. The historical flat logs can
be moved without deletion using `scripts/46_workspace_hygiene.py`; exact rules
and legacy exceptions are in `operations/NAMING-CONVENTIONS.md`.

The verified one-environment stack is installed by `scripts/setup_round8.sh`.
Do not install the combined quantization extra: GPTQModel and vLLM have an
audited protobuf metadata conflict handled by that setup script.

Round 14 can be reproduced on Pandu with:

```bash
git pull
./scripts/setup_round14.sh
unset CUDA_VISIBLE_DEVICES
./scripts/run_round14.sh 2,3 data/traces.jsonl
```

The runner is candidate- and layer-resumable and deletes reproducible losers.
Full evidence and protocol:
`experiments/rounds/r14_refinement_gsq/ROUND.md`.

Round 15 can be reproduced with:

```bash
git pull
./scripts/setup_round15.sh
unset CUDA_VISIBLE_DEVICES
./scripts/run_round15.sh 2,3 data/traces.jsonl
```

Its two sensitivity replicates use the first two GPUs concurrently;
construction/training uses the first GPU and evaluation uses every supplied
GPU. Regenerate paste-ready evidence with `python scripts/48_collect_round15.py`.

Round 17 is complete. Activation at 3.359 GB scores `.909`; Fisher at
3.350/3.359 GB scores `.912/.925`; tempered Fisher scores `.921`. None beats
the `.932` Round-16 artifact, so all four artifacts were deleted. The
activation headroom regression is paired-significant (p=.035), while the best
Fisher row is statistically tied but lower (p=.585). Do not spend another
round on a fresh global C knapsack. If the remaining bytes are revisited,
freeze Round-16 bits and add only monotonic upgrades/corrections. Reproduce:

```bash
git pull
./scripts/setup_round17.sh
unset CUDA_VISIBLE_DEVICES
./scripts/run_round17.sh 2,3 data/traces.jsonl
```

The terminal prints a progress heartbeat every ten minutes. A second terminal
can query `.work/r17/progress.json` with `scripts/49_round_progress.py show`.
Full evidence: `experiments/rounds/r17_fisher_physical/ROUND.md`.

Round 18 is complete and is the checkpoint boundary. Reproduce it with:

```bash
git pull
./scripts/setup_round18.sh
./scripts/run_round18.sh 2,3 data/traces.jsonl
python scripts/57_collect_round18.py
```

It has 46 resumable stages, a ten-minute heartbeat, four monotonic C arms and
four charged post-quantization B distillation arms. It completed in 8h07 after
a safe interruption/resume. Retain only `c_nested_tail` and `b_postq_jsd_r8`;
both are reproducible, physically valid provisional winners. The collector's
total runtime is valid, but Round-18 per-stage durations are not: repeated
completion updates overwrote old timestamps after resume. The progress helper
is fixed and regression-tested. Evidence and decisions:
`experiments/rounds/r18_checkpoint_refinement/ROUND.md`; frozen snapshot:
`checkpoints/CHECKPOINT-6.md`.

Round 19 is ready as the first post-checkpoint suite:

```bash
git pull
./scripts/setup_round19.sh
./scripts/run_round19.sh 2,3 data/traces.jsonl
python scripts/59_collect_round19.py
```

It has 48 resumable stages and eight physical candidates. C tests independent
tail-Fisher replication, geometric consensus, EOS-only sensitivity, and the
last roughly 0.5 MB above the exact Round-18 winner. B stores the best observed
JSD step and crosses rank 8/14, top64-T2/top100-T1 teacher caches, and
uniform/final-128 supervision. Design and citations:
`experiments/rounds/r19_replication_distillation/ROUND.md`.
