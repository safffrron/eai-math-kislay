# Checkpoint 17 — Round 36 policy-matched architecture crossover

Date: 3 September 2026

Status: **Round 36 complete; no frontier change; R34 retained.**

## Outcome

Round 36 completed all 94 stages in 48.1 hours on two RTX 6000 Ada GPUs. It
evaluated exact zero-overhead grafts between the retained R34 GPTQ map and the
Round-35 AutoRound-200 map under three generation policies, then froze one
nominee before exposing RIMO-N335. This is the first round whose primary model
selection explicitly includes the TA-confirmed temperature-one, thinking-on,
32,768-token contract.

The composite nominated the early-depth graft, `x_early`. It did not
generalize. Under the neutral T1 policy it scored 493/560 on the reused
checkpoint versus R34's 491/560, with 19 candidate-only and 17 R34-only
answers (`p=.86794`). On fresh RIMO it scored 129/335 versus 149/335, with
19 candidate-only and 39 R34-only answers (`p=.01193`). It also scored 23/63
versus 28/63 on the historical AIME26/HMMT26 recheck. The artifact is rejected
and no Round-36 model moves the frontier.

## Complete policy-matched evidence

| model | deterministic | neutral T1 | Qwen-card T1 | weighted composite |
|---|---:|---:|---:|---:|
| R34 | 507/560 (.9054) | 491/560 (.8768) | 508/560 (.9071) | .8946 |
| AutoRound-200 | **510/560 (.9107)** | 497/560 (.8875) | **515/560 (.9196)** | **.9050** |
| `x_gdn` | 502/560 (.8964) | **498/560 (.8893)** | 508/560 (.9071) | .8979 |
| `x_late` | 502/560 (.8964) | 491/560 (.8768) | **515/560 (.9196)** | .8979 |
| `x_early` | 504/560 (.9000) | 493/560 (.8804) | 513/560 (.9161) | **.8986 among grafts** |
| `x_mlp` | 497/560 (.8875) | 473/560 (.8446) | 506/560 (.9036) | .8768 |

The composite is `.2×det + .4×neutral-T1 + .4×Qwen-T1`. AutoRound-200 is the
main-set maximum but was a control rather than a graft nominee. `x_early` won
among challengers. The screen's four other proposed paths—full-attention-only,
per-matrix activation choice, per-layer choice and Viterbi-coherent layer
choice—serialized as duplicates of an existing parent and supplied no new
model to evaluate.

## Fresh and historical hard evidence

| model | fresh RIMO-N335 | parse | truncation | historical contest63 | truncation |
|---|---:|---:|---:|---:|---:|
| R34 | **149/335 (.4448)** | **.5881** | **.4537** | **28/63 (.4444)** | **.5079** |
| AutoRound-200 | 146/335 (.4358) | .5493 | .4925 | 26/63 (.4127) | .5397 |
| `x_early` | 129/335 (.3851) | .5134 | .5403 | 23/63 (.3651) | .6032 |

RIMO was project-disjoint and was frozen only after nomination. The 63
competition rows were already the Week-2 holdout and are only a second-seed
robustness check. They must not be pooled as 398 independent fresh questions.
No pasted paired R34/AutoRound audit is available, so their three-question
fresh difference is only a point estimate. The paired `x_early` regression is
large enough to reject the candidate.

## What actually failed

The main failure is nontermination, not parsing:

| model | RIMO errors | incorrect truncations | finished wrong | parse failure |
|---|---:|---:|---:|---:|
| R34 | 186 | 150 | 36 | 0 outside truncations |
| AutoRound-200 | 189 | 165 | 24 | 0 outside truncations |
| `x_early` | 206 | 181 | 23 | 2 |

The collector assigns `correct` before its failure taxonomy, so aggregate
truncation may also contain a capped response that still parsed correctly.
That explains why R34 reports 152 total truncations but only 150 incorrect
truncations.

Among responses that finished, `x_early` remained slightly more accurate than
R34: `.838` versus `.803` on RIMO and `.920` versus `.903` on contest63. Its
overall loss came from 29 additional RIMO truncations and six additional
contest truncations. Early-layer quantizer selection therefore changes
long-horizon trajectory stability more than conditional final-answer quality.
This is consistent with Qwen3.5's recurrent GDN-heavy architecture, but the
round does not isolate one early module family.

## What the policy matrix changed

Qwen-card T1 sampling substantially outperformed the neutral T1 proxy for every
model and reduced truncation. Examples:

- R34: `.8768 → .9071`, truncation `.0964 → .0482`;
- `x_early`: `.8804 → .9161`, truncation `.1000 → .0589`;
- `x_mlp`: `.8446 → .9036`, truncation `.1357 → .0732`.

Only temperature, the 32k cap and thinking mode are confirmed by the TA.
Top-p, top-k, repetition penalty and presence penalty remain undisclosed. The
neutral row is therefore an explicit proxy, and official-score prediction has
material policy uncertainty.

## Scope of the negative result

Round 36 closes:

- the exact `x_early` R34/AutoRound graft as a frontier candidate;
- equal 40/40/20 policy weighting as a reliable selector for this candidate
  population;
- MLP-only grafting, which regresses under all three reused-set policies;
- the tested activation/per-layer/Viterbi local selectors, which collapse to
  physical duplicates rather than discovering a new path.

It does not close:

- `x_gdn` on fresh hard data. It was the best graft under the neutral TA proxy
  at 498/560, with only 41 truncations versus R34's 54, but the frozen composite
  selected `x_early`, so `x_gdn` never saw RIMO;
- true stochastic robustness. Each temperature-one comparison contains one
  draw per question; question-paired McNemar uncertainty does not integrate
  response-sampling variance;
- deployment-matched late-trajectory learning or a large verifier-scored edge
  pool, neither of which occurred here;
- faithful VQRound/ReRound-style global optimization, which was researched but
  not implemented by this grafting round.

## Frontier and next decision

R34 `mlp4_v24k` remains the best retained 20% candidate under the resolved
official-weight denominator. R13 remains the smaller historical-ceiling
fallback. Round 36 supplies no new Week-4 model.

Before training another broad family, the cheapest unresolved causal check is
a post-selection hard audit of `x_gdn` under the most plausible official
sampling policy, paired with R34. It should not be represented as fresh
confirmation if RIMO is reused. In parallel, the substantive new-method lane
should move selection/training toward termination-aware stochastic trajectories
on a large, disjoint hard development pool; the 89%-MATH500 checkpoint is no
longer adequate as the sole promotion objective.

Detailed evidence and provenance:
[Round 36](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r36_policy_architecture_frontier/ROUND.md)
and its [machine-readable archive](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r36_policy_architecture_frontier/archived-summary.json).
