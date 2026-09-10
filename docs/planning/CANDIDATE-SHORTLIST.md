# Retained candidate shortlist

Updated after R38 failure inspection, **10 September 2026**. Maintain this
file after every round alongside the experiment trees. Purpose: distinguish
the best research model from an optional close-competitor submission. Nothing
here authorizes uploading or replacing a frozen weekly submission.

## Reading the list

- Do not sort one leaderboard across buckets, benchmarks or decoding policies.
  A slot number below is a watchlist identifier, **not a statistically established
  cross-round rank**. Scores retain their originating round; never cherry-pick
  a model's most favorable stochastic invocation as its guaranteed accuracy.
- Main means 560 questions, gate means 100. Neutral and Qwen columns are
  temperature1/thinking/32k but differ in top-p/top-k/presence penalty.
  Historical deterministic/rp1.20 scores are separated.
- The current adopted size ceilings are A931,982,809 / B1,863,965,619 /
  C3,727,931,238 bytes. Historical experiments used smaller ceilings. Candidate
  status does not certify the eventual TA accounting interpretation.
- **RESERVE** means do not propose automatic submission. The user chooses any
  trial model. Before packaging, check actual retained files or reconstruct,
  hash and charge the complete representation, then smoke-test decompression.
  Historical successful evaluation does not prove the artifact still exists
  on Pandu after cleanup. Do not keep every BF16 restore solely for this list.
  `scripts/176_cleanup_completed_training.py` removes only allow-listed old
  restores/training intermediates; all packed candidates/adapters are excluded.
- R38 Omni/DeepMath scores are frozen **verifier scores**: supplied failure
  excerpts reveal false negatives and malformed questions. Do not replace them
  with favorable hand corrections. See [failure review](../../experiments/rounds/r38_learned_representation/FAILURE-REVIEW.md).

## B / 20% — 15-model watchlist

Primary reserve: **x_gdn** for neutral T1/hard math. Secondary-policy reserve:
**R34 mlp4_v24k**. We do not yet have 15 independently confirmed contenders
under one current evaluation contract. The last entries are historical or
gate-only research fallbacks, not equally strong submission candidates.

| Slot | Model / source round | Neutral main560 | Qwen main560 | Other evidence | Disposition / submitted |
|---:|---|---:|---:|---|---|
| 1 | x_gdn, R36 model / R38 evaluation | 90.00% | 91.25% | Omni audit46%/45%; +18 answers vs R34 both seeds | **RESERVE**; not submitted |
| 2 | R34 mlp4_v24k / R38 evaluation | 86.79% | 92.32% | Omni40%/39%; deterministic90.54% in R34 | **RESERVE**, Qwen-policy reference; not submitted |
| 3 | AutoRound-200, R36 | 88.75% | 91.96% | R36 RIMO146/335; R35 confirmation260/280 vs R34 261 | Trial shortlist; not established superior; not submitted |
| 4 | x_late, R36 | 87.68% | 91.96% | No post-nomination fresh audit | Exploratory trial shortlist; not submitted |
| 5 | x_early, R36 | 88.04% | 91.61% | Fresh RIMO129/335 vs R34 149: failed transfer | Deprioritized despite main score; not submitted |
| 6 | hart_gdn_r16, R37 | 87.68% | 91.79% | Hard-dev39/100 vs R34 42; underpowered training | Research fallback; not submitted |
| 7 | gdn_kd_r16, R37 | 86.61% | 91.61% | Hard-dev40/100 vs42 | Research fallback; not submitted |
| 8 | gdn_state_r16, R37 | 85.89% | 91.79% | Nominee loses23/12 RIMO answers across seeds | Deprioritized; not submitted |
| 9 | R18 JSD-r8 on R13, R37 replay | 86.07% | 88.93% | R23 freeze87.1% historical main,44.4% holdout | **SUBMITTED Week2**, both tracks |
| 10 | R13 m3l4a8e8/token-zlib | — | — | R34 deterministic493/560=88.04%; R23 historical85.0% | **SUBMITTED Week1**, both tracks; adapter-free fallback |
| 11 | R34 mix64_activation | — | — | R34 deterministic501/560=89.46% | Historical alternative; T1 trial needed; not submitted |
| 12 | R34 mix64_fisher | — | — | R34 deterministic500/560=89.29% | Historical alternative; T1 trial needed; not submitted |
| 13 | R34 mix72_fisher | — | — | R34 deterministic493/560=88.04% | Historical fallback; not submitted |
| 14 | lookahead_all_r8, R37 | not run | not run | Neutral gate92/100; hard-dev37/100 vs42 | Gate-only, **not a confirmed close competitor** |
| 15 | hart_joint_r8, R37 | not run | not run | Neutral gate92/100; hard-dev37/100 vs42 | Gate-only, **not a confirmed close competitor** |

Same-run neutral-main ranking in R37 (six measured models): x_gdn90.00 >
hart_gdn87.68 > gdn_kd86.61 > Week2 86.07 > gdn_state85.89 > R34 85.71%.
R38 replays only the first and last of these, and R34 changes to86.79%.
Do not combine those two invocations into a false exact rank for all six.

If the aim is an informative trial while withholding both reference models,
**AutoRound-200 is the first candidate to discuss**, with x_late a less-tested
alternative. This is a planning preference, not permission to submit or a
claim they must score below the reserves on the hidden grader. A known fresh
regression such as x_early should not be selected just because its main score
looks close. Preserve a frozen model/version and local score for any trial.

Sources: [R38](../../experiments/rounds/r38_learned_representation/reviewed-evidence.json),
[R37](../../experiments/rounds/r37_hart_checkpoint/reviewed-evidence.json),
[R36](../../experiments/rounds/r36_policy_architecture_frontier/archived-summary.json),
[R34](../../experiments/rounds/r34_resolved_precision/archived-summary.json),
[Week1](../weekly/WEEKLY-CHECKPOINT-1.md), [Week2](../weekly/WEEKLY-CHECKPOINT-2.md).

## A / 10% — five current endpoints, not ten viable competitors

All use the same R38 neutral-T1 signal24. Signal is a subset of gate100, not
independent confirmation. Gate/audit scores are frozen verifier outputs.

| Model | Physical MB | Signal24 | Gate100 | Omni audit300 | Status |
|---|---:|---:|---:|---:|---|
| Direct + global codebooks | 900.751 | 2/24=8.33% | 13% | 29/300=9.67% | **Research reserve**, nonzero but not submission-ready |
| Direct local | 900.754 | 1/24=4.17% | — | — | Matched diagnostic; retain/reconstruct |
| Progressive local | 900.758 | 1/24=4.17% | — | — | Weak screen, not established zero true accuracy |
| Progressive + global | 900.754 | 0/24 | — | — | Current schedule rejected for promotion |
| Cold learned-centroid format | 900.746 | 0/24 | — | — | Incoherent control |

The1,077.115MB two-bit bridge scores4/24 and23/100 but is **not A**. Keep as
a compression-path diagnostic, not a sixth A contender. No A submission exists.

## C / 40% — 15 historical near-top designs

No current T1 C bake-off exists. This is a historical n560/greedy-rp1.20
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
