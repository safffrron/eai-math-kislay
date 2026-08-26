# Checkpoint 12 — Round 30 structured recovery

Date: 26 August 2026

Scope: physically charged behavioral recovery of Round 29's coherent
7,296-wide SwiGLU subnet, with offline teacher supervision and repeated matched
generation controls

Model: `Qwen/Qwen3.5-4B`

## Outcome

Round 30 completed all 63 stages in 15h33m with empty diagnostics. It cached
2,082,640 supervised positions from all 685 traces, trained five recovery
mechanisms, built five valid Bucket-B artifacts, and ran a frozen
n=30→repeated-n=100→repeated-n=560 funnel against both R13 and the unrecovered
7,296-wide model.

No candidate advances the Bucket-B frontier, and the recovered subnet does not
even beat its unrecovered width control. R13 remains the research reference.

## Authoritative repeated checkpoint

| model | replicate A | replicate B | pooled correct | pooled accuracy | mean parse | mean truncation |
|---|---:|---:|---:|---:|---:|---:|
| R13 physical control | .868 | .855 | **965/1120** | **.8616** | **.9545** | **.0600** |
| unrecovered width 7296 | .834 | .839 | 937/1120 | .8366 | .9060 | .1010 |
| continuous JSD → W4 | .820 | .834 | 926/1120 | .8268 | .9143 | .0911 |
| progressive KL | .820 | .802 | 908/1120 | .8107 | .8723 | .1348 |

Continuous JSD loses 11 answers to the unrecovered width control and 39 to
R13. Progressive KL loses 29 and 57 respectively. Per-example paired flips
were not included in the pasted evidence, so this checkpoint makes no paired
significance claim; both recovery arms are already lower in point estimate
than the control they were required to beat.

The same-invocation R13–width gap is 28 answers, compared with 50 in Round 29.
That movement in two unchanged controls is another direct warning against
selecting small improvements from historical or single-seed results.

## Training and physical evidence

| arm | bytes | B margin | changed codes | held-out proxy | held-out KL | selected step | result |
|---|---:|---:|---:|---:|---:|---:|---|
| exact-code KL | 1,593,698,531 | 88,701,469 | 0% | +0% | .077193 | 0 | proxy rejected |
| KL + hard labels | 1,593,699,353 | 88,700,647 | 0% | +0% | .075597 | 0 | proxy rejected |
| KL + geometry/eRank | 1,593,700,070 | 88,699,930 | 0% | +0% | .074954 | 0 | proxy rejected |
| continuous JSD → W4 | 1,593,391,217 | 89,008,783 | 3.402805% | **+37.312%** | **.050011** | 233 | generation loss |
| progressive KL | 1,594,019,815 | 88,380,185 | 3.008154% | +0% | .076721 | 0 final | generation loss |

The exact-code result repeats Round 28 at a narrower, coherent subnet: the
low-rank proposal cannot find a held-out-improving move on the realized W4
grid. Adding 5% hard-label CE or a late-layer geometry/eRank term slightly
lowers KL but does not move a single stored code at the selected state.

Progressive pruning does create cumulative physical motion, but its final
7,296 stage retains step zero and the held-out objective is unchanged. It also
has the worst repeated termination rate (`.1348`) and longest generations
(about 10.46k tokens). Progressive scheduling is not a recovery mechanism at
this data budget.

Continuous training decisively crosses the optimizer threshold: step 233 moves
3.40% of stored codes and improves the held-out teacher objective 37.3%. Yet
after repacking it scores below the unchanged width model. Its mean truncation
improves by about one point and its generations shorten by about 629 tokens,
but mean finished-answer accuracy is only about `.910`. It traded some
termination for semantic damage rather than restoring the lost function.

## What the round actually falsifies

Teacher support truncation is not the obvious culprit. Top-256 retains
99.9753% mean teacher probability mass, at temperature 1, across every usable
trace. The negative result instead separates two failures:

1. **Discrete optimization failure:** direct exact-code KL, mixed loss and the
   geometry guard remain at step zero.
2. **Objective-transfer failure:** continuous JSD optimizes the measured
   offline target strongly, survives W4 repacking, and still degrades
   long-form generation.

That second observation is the more important one. The current teacher KL/JSD
proxy is useful as a falsifier but not sufficient as a selector. A 37% proxy
gain cannot be interpreted as behavioral recovery without repeated generation.
The likely missing signal is student-visited long-horizon trajectory behavior,
not more top-k support, another exact-code estimator, or a small change to the
KL/CE mixture.

The frozen n=30 and n=100 funnel also shows why those tiers remain screens.
Progressive KL leads at n=30 (`.900`) but ends at `.8107`; continuous JSD rises
to `.870` mean at n=100 then ends at `.8268`. Those tiers correctly eliminated
gross failures, but neither selected a frontier.

## Termination diagnostic

The frozen continuous winner scores `.250` on the 60-problem 65k hard set,
with `.333` truncation, 39,317 mean tokens, and `.375` accuracy among finished
rows. Round 27's R13 diagnostic was `.450` with `.150` truncation on the same
named set. There is no same-invocation R13 65k control here, so this is not a
paired causal comparison; it is nevertheless a severe robustness warning and
provides no reason to retain the candidate.

## Frozen decision

- Retain R13 as Bucket-B research control and R18 as the frozen Bucket-C
  control.
- Do not retain a Round-30 candidate as a frontier.
- Close width-only pruning and the tested bounded prune→distill→W4 recovery
  family. Reopening it requires a different behavioral signal or substantially
  different data, not another rank, seed, loss weight, or nearby width.
- Do not optimize the current offline held-out KL/JSD in isolation. The next
  genuinely new method must train on student-visited sequences and measure
  long-horizon recurrent/termination behavior directly, while keeping repeated
  physical generation as the final selector.
- Retain the compact archive and training reports; the 3.68 GB teacher cache,
  expanded restores, and non-winning artifacts are reproducible cleanup
  candidates.

Machine-readable evidence:
`../../experiments/rounds/r30_structured_recovery/archived-summary.json`.

