# Checkpoint 13 — Round 31 on-policy frontier

Date: 27 August 2026

Scope: seven physically charged rank-8 residuals on R13, trained from 384
student-generated reasoning trajectories with identity, concise, adaptive,
JSD, hidden-trajectory, and iterative-refresh controls

Model: `Qwen/Qwen3.5-4B`

## Outcome

Round 31 completed all 83 stages in 7h23m with no diagnostics. Every package
fits Bucket B at about 1.657231 GB with 25.17 MB conservative margin. The round
produces the first repeated same-invocation improvement over R13 since the
measurement reset: identity-teacher on-policy reverse-KL scores 984/1120
(`.8786`) against R13's 960/1120 (`.8571`). It wins both checkpoint
replicates, by 19 and 5 answers.

This is a **provisional matched checkpoint frontier**, not yet a robust global
replacement for R13. The candidate does not exceed R27's historical R13 point
estimate (`.880`), and on the matched 65k hard diagnostic it loses 23/60 to
25/60. Retain its physical adapter and package, but keep R13 as the robustness
control until an independent replay reproduces the checkpoint gain without the
hard-tail reversal.

## Authoritative repeated checkpoint

| model | replicate A | replicate B | pooled correct | pooled accuracy | mean parse | mean truncation | mean tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| identity on-policy GKD | **.884** | **.873** | **984/1120** | **.8786** | .9509 | .0598 | 7,930 |
| R13 matched control | .850 | .864 | 960/1120 | .8571 | **.9536** | **.0563** | **7,781** |
| adaptive concise RKL | .852 | .845 | 950/1120 | .8482 | **.9563** | .0598 | 7,738 |

The GKD gain is 24 answers or 2.14 percentage points. It is not a termination
gain: the candidate has four more truncations, three fewer parses, and emits
about 149 more tokens. The improvement comes from answer quality among
completed responses. This is useful mechanistic evidence because it points to
student-visited distribution correction rather than brevity or EOS behavior.

The gain is not confined to the 1,000 MATH-500 rows:

| pooled subset | R13 | identity GKD | change |
|---|---:|---:|---:|
| AIME25 | 25/60 | **30/60** | +5 |
| HMMT Feb25 | 19/60 | **29/60** | +10 |
| MATH-500 | 916/1000 | **925/1000** | +9 |

Thus 15 of the 24 additional answers come from the 120 competition problems,
despite those rows being only 10.7% of the repeated checkpoint. Among finished
generations, pooled accuracy rises from about `.904` to `.934`; the adapter is
improving resolved reasoning paths rather than merely redistributing EOS.

The pasted paired report says R13-only=22 and candidate-only=27 over 560
examples. That is replicate B, where the aggregate difference is five answers.
The original collector concatenated both repeats and keyed them only by
`example_id`, so replicate B overwrote replicate A. The collector is now fixed
to preserve replicate identity. Because replicate A's raw paired flips were
not included in the pasted evidence, this checkpoint makes no pooled McNemar
significance claim. Directional replication is encouraging; it is not a
substitute for an independent replay.

## Funnel and causal interpretation

| arm | n=30 | pooled n=100 | repeated n=560 | conclusion |
|---|---:|---:|---:|---|
| R13 | .867 | .870 | .8571 | matched control |
| identity on-policy RKL | .933 | **.895** | **.8786** | provisional frontier |
| adaptive concise RKL | **.967** | .890 | .8482 | small-tier winner's curse |
| concise RKL, `1e-6` | .900 | .845 | not promoted | published-LR transfer fails |
| concise RKL, `5e-6` | .833 | not promoted | not promoted | larger update does not rescue it |
| concise JSD | .800 | not promoted | not promoted | divergence variant fails |
| hidden-trajectory RKL | .833 | not promoted | not promoted | response-hidden bridge fails |
| iterative refresh | .800 | not promoted | not promoted | second policy iteration compounds damage |

The crucial causal result is that **on-policy visitation works, while concise
conditioning does not**. Identity and adaptive arms use the same rollout
population and reverse-KL training structure. Adaptive concision leads n=30,
but loses ten answers to R13 at repeated n=560. The ordinary identity teacher
is the only mechanism that survives scale-up.

This also gives another clean warning about the funnel. Adaptive RKL appears
best at n=30 (`.967`) and remains competitive at n=100 (`.890`), then falls to
`.8482`. Small tiers remain collapse filters, not reliable selectors of
two-point frontier changes.

## Teacher and optimization evidence

All caches contain 384 trajectories and about 392k supervised positions.
Top-256 retains `.999375–.999544` teacher probability mass, so grouped support
truncation is not a plausible explanation for the ordering.

All selected adapters fit with 25.17 MB margin. Identity GKD chooses step 20
with held-out reverse-KL `.043139`. Concise `5e-6` has slightly lower held-out
loss than concise `1e-6` (`.062433` versus `.063565`) but scores worse at n=30
(`.833` versus `.900`). JSD and refresh objectives have different scales and
cannot be compared numerically to reverse-KL. The broader conclusion from
Rounds 18–31 survives: an offline objective may choose a checkpoint within a
fixed mechanism, but cannot rank mechanisms without generation.

The response-aligned hidden arm is not direct GDN recurrent-state training. Its
n=30 failure closes only the tested layer-hidden cosine bridge; direct
long-horizon recurrent-state supervision remains an open, distinct method.

## Matched 65k diagnostic

| model | correct | accuracy | parse | truncation | mean tokens | acc finished |
|---|---:|---:|---:|---:|---:|---:|
| R13 | **25/60** | **.417** | .800 | .217 | 28,284 | **.532** |
| identity on-policy GKD | 23/60 | .383 | **.817** | **.200** | **27,726** | .479 |

The adapter finishes one more example and shortens output by 558 tokens, but
loses two correct answers because finished-answer quality falls. Paired flips
are 8/6 in R13's favor, far too small to claim a decisive hard-tail regression,
but they clearly do not corroborate the checkpoint gain. The method currently
improves the checkpoint distribution, not robustness across every hard regime.

## Frozen decision

- Retain `gkd_identity_rkl`, its package report, and R13 as its required base.
- Mark it as the provisional **matched checkpoint** Bucket-B frontier.
- Do not replace R13 as the robustness control or prepare a weekly submission
  from this round alone.
- Close concise RKL, concise JSD, the tested response-hidden trajectory term,
  and the tested one-step refresh at this rank/data budget.
- Promote identity-teacher on-policy GKD to an independent replication with a
  new rollout population. A deeper run should spend breadth on training-data
  diversity and hard-tail protection, not reopen concise prompt wording or
  nearby learning-rate sweeps.
- Keep generation as the cross-mechanism selector. Validation loss remains an
  intra-arm checkpoint tool only.

Machine-readable evidence:
`../../experiments/rounds/r31_onpolicy_frontier/archived-summary.json`.
