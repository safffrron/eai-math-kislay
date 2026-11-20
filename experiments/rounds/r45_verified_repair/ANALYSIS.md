# Round45 — useful contenders, incomplete confirmation, no broad new winner

Reviewed23October2026 from the owner's evidence.json, final-evidence.txt and
failure-examples.json. The supplied numeric evidence is preserved unchanged as
[reviewed-evidence.json](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r45_verified_repair/reviewed-evidence.json). Raw generations stay on Pandu.
The scientific run completed:43 response sets including training rollouts,
14,374 responses,95,471,585 generated tokens. Four training arms completed with
nonzero deployed BF16 changes. Seven new eligible packages plus one deliberately
oversized embedding diagnostic were measured. Token-row repair correctly did
not pass its prerequisite. A was not tested. No submission/checkpoint follows.

## Matched results

Full vocabulary, BF16 thinking, T1/p.95/k20/pp1.5/rp1,32,000 tokens per question.
The supplied evaluations used vLLM0.19.1, one logical shard, memory0.92 and
max_num_seqs32. Main seed4510; GSM/contest seeds4510 and4520. GSM totals are
400 related questions from50 families repeated twice; contests are63 questions
repeated twice, not126 independent questions. Main/dev are exposed panels.

| Candidate | Main /560 | GSM /800 | Contest /126 | Interpretation |
|---|---:|---:|---:|---|
| B parent tile |508|681|68|Keep balanced default |
| B half-strength R44 update (`scale50`) |503|694|74|Transfer trade-off, not broad replacement |
| C parent R18 tail |522|741|74|Keep retained/submitted reference |
| C short2500 uniform6 |525|753|78|Cheaper plausible alternative; needs stability |

B main has12 new-only versus17 parent-only answers (exact paired p≈.458).
C main has14 versus11 (p≈.690). Differences this small do not establish a
reliable new frontier. C uniform6 lost2 main and9 contest answers in R44 but
gains3 and4 here: ranking is seed/policy-run sensitive. B's main truncations
rise5→13 despite GSM gains. C's fall11→6, but finished-wrong rises27→29.
These are not just fewer formatting failures or a uniformly better solver.

Physical B scale50 is1,720,920,448B (7,079,552B below our1.728GB ceiling).
C uniform6 is3,120,910,633B, saving51,061,004B versus the parent container.
Both are already measured models: B scales an R44 correction; C is the R44
uniform6 source model. Neither is a newly invented compression algorithm.

## We stopped confirmation too early

| Dev candidate | Correct /176 | Truncated | Mean tokens | R45 full confirmation? |
|---|---:|---:|---:|---|
| B parent |142|0|7776|Yes |
| B scale50 |144|0|8407|Yes |
| B verified CE |144|0|6060|No |
| B witness JSD |141|0|7118|No |
| C parent |147|1|7798|Yes |
| C uniform6 short |150|0|7832|Yes |
| C verified CE |150|3|7293|No |
| C witness JSD |150|0|6725|No |

The selection order was accuracy, truncation, then candidate name. An
alphabetical tie-break excluded B verified CE and C witness JSD despite
matching accuracy and substantially shorter generations. Their missing main
scores are **unknown**, not evidence of failure. R46 confirms both, then gives
every eligible new treatment the same confirmation panels without nomination.
This is a correction to our experimental design, not a new model result.

## Learning curves expose a more direct lead

Natural validation CE at steps0/256/512/768/1024:

| Training arm | 0 | 256 | 512 | 768 | 1024 |
|---|---:|---:|---:|---:|---:|
| B verified CE |.5761|.3470|.3344|.3316|.3312 |
| B witness JSD |.5761|.5748|.5777|.5817|.5857 |
| C verified CE |.5065|.2528|.2802|.3733|.4697 |
| C witness JSD |.5065|.5005|.5085|.5060|.5020 |

C CE shows substantial overfit/drift after256; the final1024-step artifact
does not represent its best observed validation point. That intermediate was
not retained. R46 reconstructs the original schedule through step256 and
saves the intermediate factors, rather than substituting a different short
learning-rate schedule. Low CE is still not mathematical accuracy: only
free-running confirmation can decide whether this lead works.

There were226 distinct B and179 C failed training questions. R45 used correct
student anchors, but only256 anchor updates of1024, and repeatedly trained
the failures.21 B/18 C failures extended beyond the16k training context.
R46's matched pairs instead use one anchor and one treatment on every step,
512 steps and lower LR; a canonical-solution control shares these changes.

## Source and lexical hypotheses

The adapted short2500 BF16 source gets523/560,372/400 GSM and42/63 contest;
original Qwen gets514,374 and34. Original contest truncation is27/63 versus6
for short2500. This supports retaining short2500 under the current32k policy,
not a claim that the original has intrinsically weaker mathematical ability.
Accuracy conditional on finishing is selected and cannot settle that claim.

Restoring full source embeddings/head into B scores140/176 versus142 for
the parent, costs2,555,083,181B (827MB over B) and increases generation length.
The gated row-repair arm appropriately stayed closed. This does not prove
all vocabulary techniques are useless, but the tested swap has no causal gain.
Do not expand it unchanged or submit its ineligible package as20%.

The short BF16 teacher fixes27 of B's52 main errors but only11 of C's38;
27 C errors are shared. On contest seed4510 it fixes7 of C's25 errors,
leaving18 shared. Teacher matching has useful B headroom but a weaker route
to perfect C. We have not saturated mathematics; the source, data and
conditioning impose a practical ceiling on this particular transfer method.

## Failures: mathematical behavior and grading defects

These are sampled examples, not a prevalence estimate. Scores were not edited.

- `math500:219`: B's parent enumerates cases, then treats4+2+4+2+4+2 as20
  instead of18. Scale50 fixes this example. Arithmetic after a correct setup
  remains a failure mode, not simply missing model capacity.
- `hmmt_feb26:11`: C parent drops the1/2/3/4 die labels and effectively treats
  every label as1; uniform6 preserves the condition and obtains875/128.
- `aime26:8`: uniform6 includes an invalid equal-sticker case, giving32
  instead of29; parent solves it. A plausible derivation can still violate
  an explicit constraint. Shorter output alone is not a correctness signal.
- `gsm43:main:16:0`: C uniform6's currency-prefixed1448 is marked wrong
  against1448. `deepmath:51162` marks equivalent ellipsis sets differently.
- `deepmath:52226` contains contradictory polynomial factorization; some
  models choose a different factor, and C CE spends the full budget on the
  contradiction. A GSM probability question also admits a percentage-point
  versus relative-percent reading. Do not train a repair merely because a
  dubious label says the original reasoning is wrong.

R45 witness-JSD supplied verified *reference answers* but did not generate
and verify an actual repaired continuation. Its next-token teacher could
still continue an invalid line of reasoning. R46 changes that premise:
generate from failed student prefixes, accept completed answer-verified
continuations, then learn only their new tokens. A matched same-question
solution CE control asks whether these trajectories add anything. Such
verification remains answer-level, not proof certification, and is used
only on training questions. No benchmark labels enter training.

## Decision

Keep A's R44 improvement and both B/C parents. Preserve B verified CE,
C witness JSD, B scale50 and C uniform6 as useful alternatives. Build
[R46](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r46_verified_continuations/ROUND.md): two overdue confirmations,
one early-step C recovery and two matched B/C repair pairs. Stop spending
on the rejected full-embedding swap and avoid further blind update-scale
sweeps. No guarantee of perfect hidden scores or superiority to every
published compressor follows from our local results.
