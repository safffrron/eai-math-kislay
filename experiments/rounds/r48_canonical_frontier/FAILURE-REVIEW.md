# R48 raw-answer review

Reviewed the supplied137.9MB failure artifact alongside metrics and collector
output. Its SHA-256 is preserved in [reviewed-metrics.json](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r48_canonical_frontier/reviewed-metrics.json).
Examples below diagnose mechanisms; they are not a prevalence estimate. No
answer key, raw trajectory or reported accuracy was changed.

| Example | Observed failure | Implication |
|---|---|---|
| `math500:223`, decimal digit sum | QTIP gets0.00021605, then repeatedly doubts decimal positioning and reaches32k without final14 | Correct intermediate reasoning can still fail termination |
| `aime26:3`, integers≤100 with a+b+ab | Counts137 factor pairs and treats representation count as distinct integers | Missing uniqueness/bounds check, not just missing tokens |
| Coffee mixture | Correct setup, then (3/5)×(5/24) becomes1/24 rather than3/24 | Elementary arithmetic reliability remains imperfect |
| Candy promotion | Applies a four-pound discount to six pounds | Quantity/condition tracking |
| Fresh puppy/store discount | Discounts adoption fee20 as well as supplies95; gives92 rather than20+.8×95=96 | Eligibility scope is lost despite fluent explanation |
| A pizza/week problem | Drifts to dozens/chips and invents a division by7 after computing112 | Semantic drift and unsupported operations |
| Cold A outputs | Multilingual/gibberish fragments and malformed boxes | Whole-model representation collapse, not parser-only failure |

QTIP B main:44 wrong,33 truncated/11 finished. Tile main:53 wrong,
7 truncated/46 finished. QTIP fresh:35 wrong,13 truncated; tile75 wrong,
4 truncated. Thus QTIP removes many completed wrong answers but introduces
or preserves expensive indecision on harder problems. More training CE or
shorter traces are not automatically the right cure; R47 demonstrated that.

Checker/data issues also exist. On `math500:248`, an equivalent negative
identity-matrix expression is marked wrong. Some synthetic flowerbed wording
does not specify gap assumptions; a zero-width interpretation is defensible
where the key expects6. A weekly-signature family and malformed reduction
variants also need a separate benchmark audit. Keep these annotations visible,
do not selectively repair labels for a preferred candidate, and do not rank
models only by the clustered synthetic GSM panel. R49 records per-family,
per-source, truncation and paired-flip diagnostics plus bounded raw excerpts.
