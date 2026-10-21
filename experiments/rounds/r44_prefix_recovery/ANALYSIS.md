# Round44 — reviewed 21 October 2026

Owner supplied `evidence.json`, `failure-examples.json`, and `final-evidence.txt`.
84 evaluations /22,746 responses /178,821,105 output tokens. All19 new physical
packages pass their ceilings. Pilot rejections are research outcomes, not failed
workers. Sampled failure excerpts are not the complete generation population.

## Matched results

GSM pools two seeds on400 related examples; contest pools two seeds on63
questions. Neither is an IID population of800/126 distinct questions.

| Candidate | Main /560 | GSM /800 | Recent contests /126 |
|---|---:|---:|---:|
| BF16 short2500 |528|748|80|
| A parent hidden8 |220|234|1|
| A offline-JSD p2 |252|282|5|
| A refreshed reverse-KL p1 |212|281|2|
| B parent tile |517|677|73|
| B refreshed reverse-KL p2 |509|683|74|
| B offline-JSD p2 |509|709|68|
| C parent R18 tail |525|746|82|
| C full-vocab uniform6 |523|747|73|
| C static-JSD p2 |523|741|76|
| C refreshed reverse-KL p1 |524|743|78|

**Decision:** A offline-JSD is a meaningful new contender (+32main;81wins,
49losses; exploratory unadjusted exact McNemar p=.00633). GSM gains48/800,
family-bootstrap interval approximately+2.125 to+9.75pp. Main truncation
11.43→6.43%, mean tokens14,613→11,855. Not a solved A bucket.

B parent remains default. Offline-JSD is a GSM specialist (+32/800, family
interval approximately+.625 to+7.625pp) but loses8main and5contest responses.
Main truncation1.07→5.18%; early objective improvement is not a frontier gain.
C parent remains default; neither nominated recovery arm beats it broadly.

Physical bytes: A offline858,313,332 (margin5,686,668); B parent1,715,523,380
(margin12,476,620); B offline1,720,929,626; B reverseKL1,720,942,394;
C parent3,171,971,637; C uniform6 3,120,910,633. No new submission implied.

## What the aggregate hides

C parent gets489/500 MATH but36/60 older contest problems. BF16 gets488/500
and40/60. This is an easy-panel ceiling, not mathematical benchmark saturation.
The teacher is the adapted short2500 source, not untouched Qwen3.5-4B.
BF16 main paired against B:21teacher-only and10B-only; do not read the
collector's first-letter parent mapping as a C comparison.

Only512 training problems, <=8k context,128 selected positions,16 validation
examples. Initial rollouts exceeding training context: B236/512, C174/512.
Teacher divergence on incorrect prefixes is not verified corrective supervision.
This round spends far more generation tokens measuring variants than obtaining
new corrective information. Wrong-prefix suffixes beyond8k are untrained.

## Failure review

- B `gsm43:p2:1:3`: ignores speed reduction;240 rather than420minutes.
- B `gsm43:main:7:0`: reads13bags as15; quantity preservation failure.
- B offline `math500:126`: correct symbolic setup,2×137 computed as268.
- B offline `math500:295`: derives useful result but continues until cutoff.
- C static `math500:228`: gives radius6 when volume288pi is requested.
- C static `math500:103`: `3 < lambda <= 4` versus gold `(3,4]`; an
  equivalent-answer grading failure, not a mathematical failure.
- GSM family33 contains inconsistent weekly-rate wording; probability and
  spacing families also contain ambiguity. Preserve official/raw scores; do
  not remove difficult families post hoc or train against questionable labels.

These are sampled examples, not prevalence estimates. Actual shard batching
settings were absent from aggregate evidence; tiny stochastic differences are
not definitive improvements.

## Changed premise for R45

The omitted-token predictor has mostly byte-count features. Its feature
function maps `form/from` and `salt/last` identically in a direct test; this
does not establish those exact tokens are omitted or explain an observed
failure. The tied input/output embedding makes a source-row swap a useful
causal diagnostic before any predictor redesign.

R45 tests source rebase, an ineligible full-embedding diagnostic followed by
a gated physically charged row repair, two scaled B updates, and verified CE
against privileged-solution-conditioned JSD with correct-student anchors.
No claim of exhausting literature, algorithmic invention, or guaranteed10/10.
