# Round46 analysis — 24 October 2026

## Decision

**No broad frontier replacement.** Retain B tile, C R18 tail, C uniform6,
B matched solution CE (contest alternative) and C witness-JSD (efficient
alternative). Reject promoting B R45 CE, B repair CE or C early CE on lower
loss, fewer tokens, or their dev ranks. No A result this round.

Source: supplied `evidence.json`, failure examples and final evidence, archived
as [reviewed-evidence.json](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r46_verified_continuations/reviewed-evidence.json). The runtime collector's
filenames are never tracked, avoiding server pull collisions. There were
10,096 evaluation responses:4,138 reused,5,958 fresh. Additionally1,215 teacher
continuations were generated (678B/537C). The pre-cleanup progress snapshot is
not evidence of a failed final run: collection precedes the last two stages.

## Matched outcomes

Single-attempt full-vocab BF16 thinking, T1/p.95/k20/pp1.5/rp1,32,000 new
tokens per question. Main/GSM seed4510; contest seeds4510 and4520.

| Candidate | Main /560 | GSM /400 | Contest /63, /63 |
|---|---:|---:|---:|
| B tile parent |508|342|35,33|
| B R45 verified CE |486|330|34,30|
| B matched canonical CE |506|336|38,38|
| B repair-continuation CE |504|336|35,34|
| C R18 parent |522|371|38,36|
| C uniform6 |525|372|40,38|
| C R45 witness JSD |523|374|39,38|
| C early CE256 |521|365|40,36|

B matched CE adds8correct contest responses but loses2main/6GSM. A
question-cluster bootstrap over the two contest draws gives approximately
−1.59 to+14.29percentage points for its mean contest advantage; this is not
a robust win. B repair loses to matched CE on main and both contest seeds.
B R45 CE's main delta is8fixes/30breaks (net−22; exact paired p≈.00047).
C witness has small positive deltas and shorter answers, not dominance.
C uniform6 still has the highest matched main/contest counts, but its ranking
reversed across R44/R45; keep the submitted C parent as a control.

GSM400 consists of50families of8related problems. Two contest draws are
63questions, not126independent questions. Main/dev are repeatedly exposed.
The local accuracy percentages are not the course's normalized score out of10.

## What actually learned

B matched and repair each used79training questions and19held-out repairs,
512updates at rank2. Matched canonical CE selected512; repair selected384.
Natural validation CE changed .57614→.37870 for matched CE, but only
.57614→.57178 for repair. Their held-out repair CE changed .63123→.62353
and .63123→.61383 respectively. These loss improvements did not establish
broad mathematical gains. C early CE used179references and256updates at
rank16; its validation minimum was step128, not the fixed exported256.

The old objective samples32evenly spaced plus32tail positions, often63unique
positions. Repeated visits to79examples can expose at most about4,977distinct
treatment prediction sites. Gradients still propagate through the full prefix;
the problem is sparse, repeated direct supervision, not zero context learning.
R47 uses fresh questions per wave and uniform completion positions instead.

C early CE removes all18contest truncations but gains only2correct responses;
it loses6GSM and1main answer. Finishing is useful but not sufficient. The
wrong-prefix continuation treatments improve their proxy while missing the
actual error or trusting a defective reference. There is no evidence that
compression alone sets an unavoidable accuracy ceiling here.

Three new packages passed: B matched1,720,938,755B (7,061,245B margin),
B repair1,720,949,792B (7,050,208B margin), C early3,213,814,704B
(242,185,296B margin). Their changed BF16 weight counts are respectively
796,683,099;697,731,655;1,358,625,904. These are real deployed changes,
not no-op training. C matched/repair were explicitly skipped:53accepted
training repairs below the required64. This is insufficient data, not a
negative test of the C continuation method.

## Failure inspection: both real reasoning errors and unreliable labels

The supplied repair excerpt is the first12outputs per band (only4questions),
not a random prevalence sample. Independent inspection found:

- `deepmath:10058`: the claimed intersection of dense open rational-centered
  intervals is not just Q. It is a dense G-delta null set strictly containing
  Q; the accepted witness repeats a defective gold answer. C repair was not
  trained, so this cannot explain C early-CE regression.
- `deepmath:10868`: the student's `u_j=1/(j+1)^2` satisfies both summability
  conditions, as does the reference `j/2^j`; exact-expression matching rejects
  a valid construction. Such problems are inappropriate binary RL rewards.
- `deepmath:10761`: the graph count81,711,714 is correct, versus gold81,709,614.
  Starting at81,807,264, subtract94,500duplicate graphs with exactly two K5s
  and5×210 for the K6graphs. Subtracting all97,650pairs double-corrects K6.
- MATH500 inequality/interval, base-notation, matrix `-I`, and currency
  formatting differences can be local-checker false negatives. Do not silently
  rewrite old scores or assume the TA uses identical parsing.
- Genuine failures remain: invalid binary split (`math500:9`), incorrect
  multiplication (`:11`), per-bag versus total quantity (`:50`), and an
  invalid algebraic substitution (`:96`). This is not merely a parser ceiling.

The trained policy needs a correctness signal, not another mandate to stop
earlier. The next experiment therefore changes objective and data while
holding deployment representation fixed. No claim that every strategy has
been exhausted or that a new algorithm has already been invented.

## Next: Round47

[R47](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r47_outcome_learning/ROUND.md) compares numeric-answer outcome
policy gradients against canonical CE on the same mixed-outcome questions,
with three actual packaged-policy refreshes. Official MATH/GSM TRAIN splits
replace DeepMath constructive-answer reward labels. All four final models
receive full confirmation, including256newly withheld problems. The reward
still validates the answer, not every reasoning step; the limitation remains
explicit. A's strongest retained model is not modified.
