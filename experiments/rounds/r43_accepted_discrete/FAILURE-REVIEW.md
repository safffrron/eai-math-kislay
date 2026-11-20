# R43 mathematical failure review

Reviewed 4 October 2026 from the supplied 11.6MB stratified failure collection.
[Selected exact excerpts](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r43_accepted_discrete/reviewed-failure-excerpts.json) and
[count reconciliation](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r43_accepted_discrete/reviewed-response-metrics.json) are retained. Excerpts
include response heads/tails, not necessarily full derivations. They diagnose
mechanisms; their frequency is not an unbiased estimate of error prevalence.
No answers, labels or scores were edited.

## Counts: timeouts are not the main remaining obstacle

| Model | Main wrong, finished+parsed | Wrong timeout | Wrong unparsed |
|---|---:|---:|---:|
| A CE parent |289|53|1|
| A hidden8 |271|56|3|
| A centers |357|14|5|
| A GDN codes |284|94|13|
| A MLP codes |387|43|17|
| B Week5 |51|6|0|
| B whole |53|6|0|
| B tile |38|7|0|
| B KL exchange |44|4|2|
| B CE exchange |52|7|0|
| BF16 |26|11|1|

These categories partition *incorrect* responses; they are not the total
truncation metric, which can include a correct extracted answer before cutoff.
On GSM, hidden8 has523 finished parsed mistakes/29 wrong timeouts/8 unparsed
out of560 errors. B KL has109/4/0 out of113 errors. Increasing the token limit
cannot directly fix most of this panel's errors.

## Concrete, independently checkable failures

1. **A hidden8 / `constraint42:09010f34dc332623508c`: arithmetic after the
   correct formula.** With23 marked out of30, the response computes
   `23*22/2 = 251`; the correct numerator is253, giving253/435. This is not a
   parser issue or a need for longer reasoning.
2. **A hidden8 / `constraint42:beaeeb63a5d6eb07101f`: changes the task after
   an arithmetic mistake.** Correct equation is `9*(6t+33)-6=1803`, so
   `54t+291=1803`, t=28. The response uses273, subtracts incorrectly, then
   invents a fixed-point interpretation and outputs5 even after its own
   substitution fails. A learned “verify” phrase is not actual verification.
3. **A hidden8 / `gsm43:p2:1:3`: drops a rate change.** Need24 miles; first
   hour covers6, remaining18 at3mph takes6h, total420min. It outputs240 and
   explicitly dismisses the stated wind-speed halving.
4. **A hidden8 / `gsm43:p2:24:1`: wrong sign and wrong unit.** Priya's ice
   cream is consumed, not burned. Ibrahim's remaining2100 calories minus
   Priya's1200 is900;325g/1500cal converts that to195g. It subtracts ice
   cream and answers a calorie difference400 instead of grams. Names/units
   also deform in the generated text; prompt text in the record is intact.
5. **A centers / `math500:282`: changes a recurrence rule.** Correct prefix
   is0,1,1,3,6,9,27,31,124,129. It changes which integers multiply and loops
   back to1/2, finally answering150. Lower validation loss did not preserve
   execution of the explicit algorithm.
6. **A centers / `math500:213`: right telescoping identity, wrong boundary.**
   `F[n+1]/(F[n]*F[n+2]) = 1/F[n] - 1/F[n+2]` leaves1/F1+1/F2=2.
   It drops a boundary term, obtains1, then asserts an unsupported adjustment
   to1/2. This is solution faithfulness, not box extraction.
7. **A MLP/GDN codes: elementary operations break.** MLP on
   `constraint42:02aab05b48b5ca5f9a94` turns inverse `+5` into `-5` and makes
   several arithmetic errors; t=34 is obtained directly from(1579−49)/45.
   GDN on `constraint42:c013fe40d152a81ac053` computes9*8/2=39 instead of36;
   on `constraint42:9233bdd77297283b94fa`,26*25/2=355 instead of325 and
   13*12/2=126 instead of78. Fully finished outputs can be substantially damaged.
8. **B tile / `aime25:22`: recognizes examples but misses an interval.**
   It spots greedy coin failures at30,40,80,90 but counts only these four
   values per100, ignoring nearby residues, then reports960 instead of610.
   The exact gold can be checked by dynamic programming over1…1000.
9. **B tile / `aime25:1`: wrong vertex order.** Prompt asks polygon AFNBCEM;
   response explicitly uses AFBNCEM in shoelace and returns36 rather than588.
   Coordinates are mostly meaningful; entity/order preservation fails.
10. **B tile / `hmmt_feb25:16`: unjustified exclusivity.** Repeating a
    permutation three times is a valid family, but it is not exhaustive.
    Already `AAABBB` meets the equal-between-occurrence condition for two
    letters and is not `(AB)^3` or `(BA)^3`. The response's “only” assertion
    discards the missing factor2^25 from the supplied gold2^25*26!.
11. **B KL / `math500:491`: misses an explicitly optional category.** Three
    hairstyles plus bald give4 choices; total4*2*1*2*2*2=64. It treats bald
    as irrelevant and returns48. Again, data/condition fidelity is central.
12. **B KL / `gsm43:p2:46:3`: forgets the requested denominator.** After
    correctly computing2300 available seats, it claims no graduate count is
    given, despite1150 graduate seats, and returns2300 instead of2 tickets.
13. **BF16 also has condition failures.** On `gsm43:p2:12:2`, the remaining
    plate holds90 almonds. Of600 remaining almonds,150 exceed existing
    bowls+plate capacity, so5 extra bowls suffice; BF16 ignores the plate
    and returns8. On `gsm43:p2:45:1` it ignores “including the plant's width,”
    fails to buy the third plant, and misses the discount: expected cost1,
    output6. Compression worsens but does not create every such weakness.

## Data ambiguity: fresh is not infallible

`gsm43:p2:33:1` deserves source-label review:17 signatures in3 weeks, then
“reducing her weekly collection by5” does not imply a future rate of5/week.
The supplied gold19 equals `(120−17−31)/3−5`, which appears to use5 as the
future rate, not a reduction. Assuming the old average17/3 and subtracting5
instead gives70/3 per week (rounding/constant-rate assumptions remain).
BF16 returns24 with a worst-case interpretation. This flags a wording/gold
concern, not a certified alternative gold. The same template appears in
`gsm43:p2:33:0`, where B KL degenerates into repeated1s.

Keep the original panel and scores; do not retrospectively remove the family
to help a preferred model. A future benchmark audit should precede outcomes.
The additional supplied nonambiguous arithmetic, rate-change and composition
failures independently establish substantial capability loss and headroom.

## Implications for the midsemester decision

Hidden8 is better supported than the other A candidates but is not robust:
basic computation, entity binding and carrying conditions across long solutions
still fail. Tile/KL are useful B alternatives, not guaranteed TA winners.
Some loops persist, but training only for termination or accepting lower
teacher-forced loss misses the main remaining failure classes. No new research
run is started now; first preserve these models and verify the submission
contract when the TA material arrives.
