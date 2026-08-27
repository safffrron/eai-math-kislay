# Checkpoint 14 — Round 32 reliability audit

Date: 27 August 2026

Scope: independent identity-GKD replication plus data scaling, early/late
position weights, FiRe-style filtering, verified teacher rescue, and a second
identity-policy iteration; seven charged rank-8 Bucket-B adapters

Model: `Qwen/Qwen3.5-4B`

## Outcome

Round 32 completed 91/91 stages in 11h13m with no diagnostics. Every adapter
fits Bucket B at 1.657235–1.657246 GB with at least 25.15 MB margin. No model
moves the frontier.

The exact new-seed replication and the frozen Round-31 adapter both score
972/1120 (`.8679`). R13 scores 966/1120 (`.8625`). Against R13, replication
has 59 candidate-only and 53 control-only answers: a net six, with exact
McNemar `p=.6368`. Against the frozen Round-31 adapter it is exactly neutral:
53 wins and 53 losses. Round 31's apparent +24-answer gain therefore contracts
to a noisy +6 under independent measurement.

## Authoritative repeated checkpoint

| model | replicate A | replicate B | pooled correct | accuracy | parse | truncation | mean tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| R13 | .8625 | .8625 | 966/1120 | .8625 | **.9554** | **.0509** | **7,802** |
| frozen Round-31 identity | **.8679** | .8679 | **972/1120** | **.8679** | .9446 | .0616 | 8,089 |
| new identity replication | .8571 | **.8786** | **972/1120** | **.8679** | .9509 | .0589 | 7,947 |
| all-685 identity | **.8679** | .8643 | 970/1120 | .8661 | .9429 | .0598 | 7,999 |

The replication's two halves differ by twelve answers and reverse its ordering
against R13: `−3` in A and `+9` in B. Across both halves, 112 problems flip
between R13 and replication to produce only six net answers. This is a weak
signal sitting on a large chaotic response boundary, not a stable new model.

## What is working

Identity-teacher OPD remains the only coherent training family. Its independent
adapter does not collapse, exactly matches the frozen Round-31 adapter in total
correctness, and retains a small hard-problem direction:

| pooled subset | R13 | frozen R31 | new replication | all-685 identity |
|---|---:|---:|---:|---:|
| AIME25 | 30/60 | 31/60 | **35/60** | 33/60 |
| HMMT Feb25 | 23/60 | 24/60 | 25/60 | **26/60** |
| MATH-500 | **913/1000** | 917/1000 | 912/1000 | 911/1000 |

The new replication gains seven competition answers and loses one MATH-500
answer versus R13. This is mechanistically more interesting than its pooled
`+6`, but the 120 competition rows are too few for a frontier claim.

The BF16 teacher also contains useful complementary paths. Under independent
8k sampled rollouts the R13 student solves 439/685 and the teacher 462/685;
56 student failures are teacher-correct. An oracle trajectory mixture would
therefore solve 495/685 (`.723`), 56 more than the student. The missing gain is
not absence of teacher information; it is failure to transfer that information
through the current objective.

At 65k, frozen R31 scores 29/60, replication 28/60, and R13 27/60. The previous
Round-31 hard-tail reversal does not reproduce, but paired differences remain
tiny (`6/5` replication/R13 flips and `7/8` replication/R31 flips). This is
consistent with a neutral family plus invocation variance.

## What is not working

- Scaling identical training from 384 to 685 records improves held-out KL
  `.039120→.037052` but loses two checkpoint answers to the 384-record model.
- IW and FiRe each pool exactly `.860` at n=100, equal to R13; neither earns
  full evaluation. The late-position arm worsens n=30 truncation to `.133` and
  output length to 10,191 tokens.
- Teacher rescue finds 56 useful trajectories, yet its trained model reaches
  only `.900` at n=30 and is screened out. Outcome information exists but the
  prefix loss fails to convey it.
- The second policy iteration is trained from a much worse sampled policy:
  frozen R31 rollouts score `.536` with `.476` truncation versus R13's `.641`
  and `.369`. Refresh therefore compounds a rollout/deployment mismatch.
- Small-tier selection remains unreliable. Scale identity goes `.910/.850` at
  n=100 and then `.868/.864`; FiRe goes `.840/.880`. Three n=30 models at
  `.933` do not produce a checkpoint frontier.

## Leading diagnosis: the method is not actually on the deployed horizon

The cache truncates every training response to 3,072 tokens and the full
sequence to 4,096 tokens. It then samples at most 1,024 positions from that
prefix. Round-32 evaluation instead uses 32,768 tokens, and the hard diagnostic
uses 65,536. Consequently:

1. `late_identity_685` emphasizes the end of the first 3k tokens, not the
   answer, `</think>`, or failure region of a 20k–65k trajectory.
2. The rescue arm may choose a verifier-correct teacher trace, but training
   often never sees the part where that trace diverges successfully or emits
   its answer.
3. FiRe confidence is measured only along the early student prefix, so it
   cannot filter late confident errors, loops, or failed termination.

There is a second policy mismatch. Training rollouts use temperature 1, no
repetition penalty, and an 8,192-token cap. Deployment uses greedy decoding,
repetition penalty 1.20, and 32k/65k caps. The frozen R31 adapter is slightly
better under greedy evaluation but dramatically worse under the sampled
rollout policy. Thus the project has changed the data from offline to
student-generated, but it is still off-policy relative to the actual evaluator.

The teacher advantage is also modest and non-monotonic: it rescues 56 student
failures while losing 33 student successes. Uniform reverse KL trains on both.
Mean teacher confidence is not an outcome verifier, and a confident teacher can
still be wrong. More prefix records cannot fix these three mismatches.

## Raw failure analysis

The server-side `failure-analysis.md` report has now been inspected. It reveals
two substantive ceilings and one measurement problem.

| model, pooled checkpoint invocations | failures | finished wrong | truncated | finished unparsed | high-repeat failures |
|---|---:|---:|---:|---:|---:|
| R13 | 154 | 95 | 55 | 4 | 32 |
| frozen R31 | 148 | 76 | 68 | 4 | 37 |
| identity replication | 148 | 83 | 64 | 1 | 30 |
| all-685 identity | 150 | 78 | 67 | 5 | 29 |

Answer formatting is not the bottleneck: only 1–5 finished responses per model
are unparsed. Roughly two fifths of failures truncate, often after entering an
obvious repetitive attractor. The remaining majority finish with a parsed but
wrong answer and frequently justify it with an invented symmetry, an unchecked
counting formula, an incomplete surface unfolding, or an explicit guess about
the problem's “intended” form. The reported high-repeat counts are conservative
lower bounds: the first detector undercounted operator-adjacent numeric loops
such as `+10+10+10`; the inspector has been corrected for future regeneration.

The identity adapters do not reliably fix termination. R13 has 55 pooled
truncations; frozen R31, replication and scale have 68, 64 and 67. The 65k
diagnostic makes the trade clearer: replication reduces truncation from 14 to
10 versus R13, but finished-wrong failures rise from 19 to 22 and accuracy gains
only one answer. Extra tokens often convert a loop into a confident wrong
answer rather than a solution.

### Representative evidence

- `aime25:8` is truncated by every one of the eight 32k invocations. Runs cycle
  through guessed roots, numerical trials and repeated algebra without finding
  the rotated-parabola derivation.
- `aime25:13` is also truncated by all eight 32k invocations. At 65k all three
  models finally answer, but all are wrong: they choose an unsupported vertex
  or heuristic geometric-median expression. This directly confirms that token
  budget alone changes failure type, not reasoning quality.
- `math500:154` finishes in every invocation, but every model unfolds the room
  incorrectly and produces different radicals. `hmmt_feb25:23` similarly
  invents midpoint symmetry or a convenient intermediate radius. These are
  stable reasoning failures, not termination or parser failures.
- `hmmt_feb25:14` and `hmmt_feb25:16` reach 65,536 tokens in every model with
  tail repetition around `.99–1.00`. These are genuine decoder attractors.
- Paired flips go in both directions. Replication escapes R13 loops on
  `aime25:9`, `aime25:24` and `hmmt_feb25:2`, but turns R13 solutions such as
  `hmmt_feb25:1`, `hmmt_feb25:15` and `aime25:26` into truncation, numeric
  enumeration or even off-topic HTML. It is perturbing trajectories rather
  than selectively transferring correct reasoning.
- `aime25:10` is especially diagnostic: R13 is wrong and replication correct
  in invocation A, then R13 is correct and replication wrong in invocation B.
  The knowledge ordering itself reverses under the nominally matched run.

There are 23 problems failed by all eight checkpoint invocations and 21/60
failed by all three 65k models. These stable sets are the correct targets for a
changed-premise bridge; the large paired-flip set is primarily a robustness
problem.

### Greedy evaluation is empirically unstable

Repeated n=560 invocations flip correctness on 58 R13, 54 frozen-R31, 62
replication and 54 scale examples. Almost every response changes, with mean
absolute length differences of 2,739–3,131 tokens. These are seed 3201 versus
3202 runs, not byte-identical replay; however, the runner passes temperature
zero, where the seed should nominally be irrelevant. The long-horizon vLLM
contract is therefore empirically invocation-sensitive across seed and dynamic
batching. A six-answer frontier claim is far below that observed sensitivity.

The next suite must first isolate seed, shard/batch-order and kernel effects on
one frozen model. All candidate comparisons must remain paired and repeated.
Training should then use deployment-matched rollouts and sparse windows at loop
onset, teacher/student divergence, `</think>`, and the final answer. Verified
correct/incorrect trajectory pairs should supply sequence-level preference or
outcome credit; repeating n-grams and known failed continuations should be
explicit negatives. This is a different objective, not another prefix weight.

## Frozen decision

- Do not promote a new Round-32 adapter or replace R13 as robust control.
- Keep identity-prefix OPD as a weak reproduced direction, not a frontier.
- Close more examples, IW/PW prefix weighting, FiRe prefix filtering, coarse
  rescue, and refresh under this exact 3k-prefix/rank8/sampled-policy contract.
- Do not respond with another rank, seed, learning-rate, or early-prefix sweep.
- Treat nominally greedy invocation instability as a first-class measurement
  problem; never promote from one n=560 invocation.
- The next changed premise must align rollouts with deployed decoding and train
  sparse windows at loop onset, correct divergence, answer and termination, or
  use trajectory-level preference/outcome credit. It must route away
  teacher-wrong paths and protect already-correct student trajectories.

Machine-readable evidence:
`../../experiments/rounds/r32_reliability_opd/archived-summary.json`.
