# R47 sampled failure review

Source: supplied `failure-examples.json`, hash in [review-inputs.json](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r47_outcome_learning/review-inputs.json).
Deterministic up-to8 samples/category are **not prevalence estimates**. Tails
are truncated; no claim to have inspected full server generations. Selected
parent/new excerpts are retained in [reviewed-failure-excerpts.json](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r47_outcome_learning/reviewed-failure-excerpts.json).
Original automatic scores remain unchanged.

| Example | Observed change | Independent check / interpretation |
|---|---|---|
| `r47:gsm:main:7094`, B CE loss | Bike3miles/day, age13→16: parent3285, CE9 | `3×365×3=3285` under the source's365-day convention. CE changes daily mileage into annual mileage. Unit/relationship loss, not truncation. |
| `r47:math:algebra:742`, B CE loss | `10^-2 ×5^0 /10^-3`: parent10, CE100 | `5^0=1`, exponent `−2−(−3)=1`. CE tail asks for a final answer and emits100 without solving. |
| `gsm43:p2:8:3`, C CE loss | Marked balls: parent34, CE168 | Tennis `240/4/3/5=4`; golf `(240−60)/3/2=30`; total34. CE's worked numbers include120,60,335,495 and its final168 disagrees even with its own text. Arithmetic and internal-consistency collapse. |
| `gsm43:p2:43:0`, C CE loss | Rabbits33, total220: parent15%, CE17.6 | All66white animals belong in the denominator, not just33rabbits. `117+13+66+24=220`; `33/220=15%`. CE excludes the other33white animals. |
| `r47:math:counting_and_probability:514`, C CE loss | Divisors of `2^4×3^3×5^2×7^2`: parent180, no parsed new answer | `(4+1)(3+1)(2+1)(2+1)=180`. New tail counts unrelated partitions/coefficient7: problem drift, not evidence the true task needs more tokens. |
| `r47:gsm:main:7152`, B RL loss | Dorothy red/blue glass: parent57, RL39 | Red `2(3+9)=24`, blue `3×11=33`, sum57. RL drops Rose's9red pieces. C CE separately emits45 on the same question. |
| `r47:gsm:main:2413`, C RL loss |20nickels,60dimes,40additional nickels: parent$9, RL$3 | Final60nickels=$3 plus60dimes=$6. RL explicitly discards dimes as “fluff.” A wrong relevance decision, not merely a computation slip. |
| `r47:gsm:main:3777`, C RL loss | Parent135, RL90 on sibling relationships | `J=4×60−60=180`, `C=3×60/4=45`, difference135. New text asserts3/4of an integer cannot be integer and invents unrelated gender counts. |
| `math500:248`, B CE apparent win | Parent`−I` marked wrong, CEexplicit2×2matrix marked correct | Matrix trace1/determinant1 gives `A²−A+I=0`, `A³=−I`, `A⁶=I`; `A²⁷+A³¹+A⁴⁰=−I`. Both answers are mathematically equivalent. Checker/context limitation; not a genuine reasoning gain. |

Some parent and new outputs also garble entity names despite the supplied
problem text being clean. Full-vocabulary generation does not mean every
embedding row is pristine; however these samples alone cannot localize that
effect to embeddings, tokenizer handling or subsequent weights. Preserve the
raw inputs/outputs and compare matched new representations. Do not relabel
all errors as tokenizer bugs without evidence.

Contest samples include unsupported existence claims and guessed constants
after abandoning a derivation. Those reinforce the distinction between
finishing and solving. The simple checked losses above already establish that
R47's regressions cannot be explained solely by an exhausted hard benchmark.
