# Technical retrospective through Round 37

## R37 update — 9 September 2026

The GDN-only R36 crossover was not exhausted: its preplanned R37 audits yield
+27/+16 RIMO and +6/+4 contest answers under neutral T1. It truncates 114/470
RIMO runs versus R34 207/470, with overall accuracy 54.89% versus 45.74%.
However, Qwen-policy main loses 10/560 while neutral main gains 24/560. This is
a deployment-policy trade-off, not universal dominance or a novel quantizer.
The frozen nomination veto missed a useful hard-math challenger by requiring
each policy within 1.5 points; keep that historical outcome but do not repeat
the single-boolean interpretation. Future selection should state a primary
policy and preserve non-dominated alternatives.

The new recovery ladder remains in the proxy-loss trap: all six selected
adapters improve their own validation losses, none beats R34 on hard-dev100,
and the readout-loss nominee regresses by 35 correct responses over two RIMO
seeds. BF16 merge retains changes, so this is not a no-op explanation. Yet the
failure-learning hypothesis was not adequately tested: nine unique failed
training examples, 247 correct anchors, 32 optimizer steps. The ~98%-solved
verified-trace pool is the wrong source for abundant hard failures. Do not
close large-scale failure-conditioned recovery or faithful direct-code QAT
from this bounded surrogate. Mine verified repairs before more loss variants.

The exact outer-codec sweep saves only 3.98 MB; no promotion. A gets no new
evidence in R37 and is now a main research priority rather than paused: gradual
rate reduction with a learned packed representation is different from previous
cold-start extreme quantization. C remains a reference. No automatic narrative
checkpoint or submission. [Full evidence and interpretation](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r37_hart_checkpoint/ROUND.md).

## Historical R35 retrospective (retained)

This is the mechanism-level view of rounds 1–35 and the Week-2 submission.
Chronological details remain in each round document. Here, a technique
counts as a model improvement only when a physically valid artifact improves
generation—not when a proxy loss, nominal bit count, or uncharged model moves.

## Executive verdict

| bucket | best observed | robust reference | confidence and action |
|---|---:|---:|---|
| A / 10% | no correct candidate | none | pause; every training-free and local-learning path scored zero |
| B / 20% | **R34 mlp4_v24k 507/560 = `.9054`**, expanded budget | **R13 493/560 = `.8804` deterministic R33/R34** | promising capacity/vocabulary trade-off; independent confirmation pending; historical-budget fallback retained |
| C / 40% | R18 `.946` historical; **`.916` frozen reset** | exact gate replay; Round-23 `.918` | stable retained C control |

Round 33 is measurement progress, not a model improvement. Disabling V1
multiprocessing produces 100/100 exact greedy replay; default same-seed runs
change every response and flip 18 answers. Temperature-zero seed changes are
now demonstrably inert, so duplicate runs are not independent `n=1120`
evidence. Under the deterministic contract R13 scores 493/560, frozen R31
484/560, and the best Round-33 artifact 485/560. The new artifact also loses
the 65k hard comparison 25/60 to 29/60.

The preference-learning branch is not exhausted. Two identical greedy
populations leave 33 unique negatives, and the trainer's 48-example validation
request holds out 32 of them. Four intended preference arms therefore train on
one pair each, with different seeds changing that pair. The routed arm is
mostly 653 gold anchors. Moreover, the “tail” objective sees the end of an 8k
prefix, not the actual 32k loop tail. Reject these exact artifacts without
claiming SimPO, DPO, unlikelihood or outcome routing failed as methods.

Week 3 was skipped. Round 34 tests the Week-4 accounting omission: using the
resolved 9,319,828,096-byte HF weight files makes B 1,863,965,619 bytes.
All eight physical arms fit and exactly match their requested GPTQ widths.
The 1,776,135,539-byte all-MLP4/embedding4/vocab24k candidate scores **507/560**,
up fourteen answers, and **34/60** at 65k, up five. It is 149.65 MB larger than
R13 and does not fit the historical B ceiling. This is a useful empirical
capacity trade-off—not proof of a better equal-budget compression algorithm.
The denominator remains an explicit interpretation, not TA-confirmed acceptance.

Completion is the principal aggregate change: mean tokens fall 13.61%,
truncations 29→16, high-repetition failures 17→9, and finished-wrong 38→37.
MATH supplies +10 correct, AIME +3 and HMMT +1; AIME's seven truncations remain,
so its conditional reasoning improves as well. We cannot attribute the result
only to MLP W4 because embedding precision and output vocabulary change too.
The paired test has 32 gains/18 regressions (p=.0649); hard-tail 9/4
(p=.2668). Candidate selection, reused benchmarks and overlap between hard-tail
and checkpoint limit inference. Freeze this candidate for independent
confirmation while retaining R13 and C; do not pool the diagnostic as extra n.

W10/W11 attention and BF16 embeddings lose the gate. Activation top64 scores
501, Fisher top64 500, and Fisher top72 493. The latter reduces loops but
increases finished-wrong answers to 50: allocating more precision is not
monotonically better. The moment heuristic does not establish Fisher superiority
and is not a faithful ScaleBITS implementation. The best controlled depth
continuation is fixed MLP4, vocab24k/30k × embedding W4/W8, subject to measured
physical size. The winner leaves 87.83 MB headroom under the stated ceiling.

This result argues that earlier stagnation involved an unnecessarily tight
accounting constraint **as well as** replay instability and mismatched training
signals; it does not retroactively validate failed QAD/OPD objectives. The
larger-population common-split true-tail learning lane stays open. GPU work
finished in 6h31m; the 58/60 excerpt-collector error affects final reporting and
cleanup only. The repaired CPU-only finalizer and real-collector regression tests
address that orchestration gap. Full analysis is in
[Round 34](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r34_resolved_precision/ROUND.md).

Round 28 moves no frontier and closes the tested all-body exact-grid QAD
parameterization. All four global arms retain step zero, so their n=30/n=100
score differences are pure measurement variation. Repeated n=560 means are
R13 `.8714`, global Fourier `.8598`, and confidence-Fourier `.8688`. The local
arms move at most 1,587 of 3.27B codes. At the Round-28 close, ASTC, coupled
structured pruning, SLiM and tile entropy were bounded screens awaiting the
physical tests reported next.

Round 29 physicalizes those premises and moves no frontier. Pooled repeated
n=560 is R13 `.8643`, ASTC-20 `.8625`, and width-7296 `.8196`. ASTC establishes
a near-neutral coupled block codec but loses two answers and eleven additional
terminations. SLiM/PATCH post-hoc 2:4 recovery collapses at n=30 even as rank-32
slightly lowers tensor RMSE. Coupled width removal remains coherent and frees
88.7 MB, but loses 50/1120 answers before distillation. Exact tile-rANS is
1.025 MB larger than zlib. The representation screens are now physical
evidence, not promotion-only proxies.

Round 25 also moves no frontier. Its direct GDN code map wins the n=100 gate
at `.910` but scores `.861` over n=560 versus `.889` for same-run R18. The
physical realized-code training path is valid; the tested low-rank STE proposal
and gate selector are not a B improvement. Twelve final cross-domain premises
fail their gates. Butterfly and succinct sparse residuals alone earn one
physical promotion each before the known-tree phase closes.

Round 22 moved no frontier. LZMA makes full adaptive-codebook artifacts fit,
but every AAAC row significantly loses to R18. Stochastic projection reaches
`.891` without adapter bytes, but equal-gain seeds score `.871` and `.891`.
Therefore neither lower local distortion nor unbiased expected codes is a
submission-selection rule. Round 23 then froze all comparisons in one matched
invocation, reconstructed every artifact, and exposed the checkpoint/holdout C
conflict instead of hiding it. The exact Week-2 submission decision and URLs
are in `../weekly/WEEKLY-CHECKPOINT-2.md`; the bounded next campaign is in
`../planning/WEEK3-PLAN.md`.

## Round 27 changes the interpretation, not the submitted files

All 34 reset stages completed on immutable snapshots. The current-protocol
n=560 scores are BF16 `.943`, R13 B `.880`, R18 B `.852`, and R18 C `.916`.
This is not a new model-selection round, but it invalidates two assumptions
used by the earlier narrative.

First, R18 B is not a robustly established improvement over R13. Round 23 put
the adapter ahead `.871/.850`; the reset reverses that ordering by 2.8 points.
The frozen gate and two-seed 65k means also show no R18 advantage. Worse, an
identical requested R18-B gate replay changes all 100 response strings and
moves accuracy `.860→.890`. Until that variance is isolated, one- to
three-point B deltas cannot select methods. R13 is now the appropriate robust
control because it is smaller, simpler, and wins the largest frozen run.

Second, explicit EOS did not produce a demonstrated gain. R18 C repeats exactly
and is byte-identical between explicit and implicit stop runs. R18 B changes in
both its ordinary repeat and EOS contrast, so the apparent EOS movement is
confounded. The stable fact is termination capacity: on the hard 60-example
development set, 65k raises B `.350→.450` and C `.583→.650`; every truncated
generation is wrong.

The reset also resolved the arithmetic. Upstream BF16 weight files total
9,319,828,096 bytes, not the conservative 8,412,000,000-byte text-only working
denominator. R18 B/C occupy 17.782%/36.046% of resolved weights. If that is the
grader's rule, the search had been locally optimizing under ceilings that are
181.6 MB and 367.9 MB too low. Round 34 now adopts that stricter HF-weight-file
reading explicitly and reports the assumption beside every candidate. It does
not use the larger all-repository total, change historical decisions, or claim
official acceptance before evaluation.

## Round 28 makes the variance causal

Round 27 showed non-exact B replay; Round 28 supplies the missing no-change
experiment. All four sequence-global QAD artifacts serialize the same deployed
code grid as their initialization. Nonetheless their small-gate accuracies
differ, confidence-Fourier ranges `.850–.930` across n=100 repeats, and R13
itself ranges `.900–.850`. Because the physical treatment is null, these
differences cannot be credited to compression training.

The repeated checkpoint prevents the resulting winner's curse. Confidence-
Fourier wins the candidate-only n=100 mean at `.890`, then scores `.8688` over
two n=560 runs versus `.8714` for R13. It also has lower parse and higher
truncation. This is stronger than an ordinary negative comparison: the method
fails its mechanism gate (no realized code motion, no held-out JSD change) and
its model-selection gate.

Matrix-local QAD reaches the same boundary differently. Scale optimization
reduces a weighted proxy by 1.75% without changing codes; fixed-scale STE moves
only 1,587 of 3.27B codes; Fourier variants move three and one. These results
close more learning-rate/estimator/seed sweeps over the same independent
integer grid. Reopening discrete training requires a parameterization that
crosses thresholds and a behavioral held-out objective that improves before
generation.

The breadth screens are deliberately weaker evidence. ASTC, structured
pruning and SLiM improve representative reconstruction, while tile entropy
passes an exact-storage premise. They are promotion rights, not model wins.
The next audit must construct and charge each whole-model representation; the
project will no longer count a five-second proxy as equivalent to a generated
candidate.

## Round 29 converts breadth proxies into model evidence

All seven size-valid representations restore, so Round 29 isolates method
quality rather than packer failure. The strongest result is ASTC-20's
near-neutrality: changing 15 MLP tensors costs only two pooled answers relative
to R13. It is still not a frontier because parse and truncation also move in
the wrong direction. ASTC-50 is 12.9 MB outside the conservative ceiling; its
lower RMSE is not a quality result and does not justify a budget sweep.

Post-hoc 2:4 sparsity fails much more sharply. SLiM rank 8/32 scores 1/30 and
0/30; PATCH rank 8/32 scores 1/30 and 6/30. Rank-32 improves local RMSE in both
families, yet only PATCH shows partial behavioral recovery. That disconnect
repeats the Round-24–26 lesson at a less extreme rate: local reconstruction is
not a reliable model selector. Close small rank, seed, and tile-fraction
extensions of these project-native physical ports.

Coupled SwiGLU pruning is qualitatively different. Width 7296 remains coherent
over 1,120 problems, and width 6912 degrades monotonically at n=100. It is not
a viable model as packed, but it is the first tested structural removal that
leaves a healthy enough subnet to train. The one earned continuation is
therefore the missing canonical sequence—structured prune, behavioral
distillation, then quantization—using the 88.7 MB margin for recovery. Another
width-only grid would be local optimization.

The tile codec resolves its premise exactly: 1 MiB independent order-0 rANS
tiles reproduce the raw SHA-256 but occupy 1,025,138 more bytes than zlib. Any
return must add semantic contexts or separate symbol streams; tile-size tuning
alone does not change the failed entropy model.

## The search was broad inside one increasingly local basin

The project tested many levers independently and in composition, but mostly
under the same 8.412 GB denominator, short2500/229-trace source, R13/R18
representations, reused development sets, and 32k/rp1.20 evaluator. The table
below maps project-native tests; it does not prove that canonical research
implementations or large-data QAT are exhausted.
Round 24 additionally ports seven changed-premise ideas from current literature
onto real Qwen3.5 activation fields rather than accepting architecture claims
from their source repositories:

| axis | explored mechanisms | current conclusion |
|---|---|---|
| decoding | repetition penalty, length behavior, termination diagnostics | rp=1.20 is essential; decoding cannot restore destroyed reasoning |
| scalar quantization | RTN, GPTQ, mixed component widths, group sizes | calibrated GPTQ is foundational; finer groups are not a free rescue |
| storage | physical bit packing, vocabulary rows, predictors, zlib, LZMA | codecs and row prediction enable bands but do not create quality by themselves |
| training source | original, short2500, balanced6000, position-weighted traces | short2500 is the retained source prior; more/balanced data was not automatically better |
| allocation | tensor/block activation error, Fisher, tail Fisher, consensus | moderate activation blocks are robust for C; global reallocation and tail ranking do not replicate |
| learned correction | hard CE, KL, mixed, grouped JSD, rank/scope/timing | teacher-distribution matching works best; local adapter extensions are saturated |
| representation | sharing, sparse/VQ, Hadamard, sigma-delta, GSQ, adaptive codebooks | every tested A representation fails; AAAC lowers local error but hurts generation |
| discrete recovery | deterministic and stochastic projection into frozen codes | nearest rounding erases updates; stochastic maps are seed-sensitive and not reliably selectable |
| validation | n=12/30/100/560 funnel, paired flips, exact no-change controls, R33 replay audit | single-process non-eager greedy is exact; seed repeats are not independent samples |
| changed representation | TWLA, NanoQuant, KronQ, trellis/E8, ExTernD, recurrence-aware ternary, predictive residuals | even 39–75% local proxy gains can become zero whole-model accuracy |
| final cross-domain audit | hyperprior/DPCM, butterfly/KLT, GDN balance, sparse/OPQ, TT/Haar/MPO, LittleBit, THC/dictionaries, learned 2-bit | 12/14 gates close; butterfly and sparse residual remain promotion-only |
| direct realized-code training | all/attention/GDN scopes, rank2/4/8, radius1/2, uniform/tail objectives | physical path works; GDN `.910` gate becomes `.861` checkpoint vs R18 `.889` |
| on-policy distillation | identity/concise teachers, reverse-KL/JSD, reliability, rescue, refresh | R31's provisional gain shrinks in R32 and reverses under deterministic R33; prefix contract closed |
| outcome preference | gold SFT, full/boundary SimPO, anchoring, unlikelihood, routing | exact SFT recipe loses; one-pair train split and prefix cropping invalidate broad preference closure |

The search is globally constrained now, not exhausted in principle. New work
must change a failed premise—such as training the realized discrete codes
end-to-end—not add another rank, alpha, seed, or local proxy to a closed branch.

Round 24 supplies the decisive bridge to that next phase. NanoQuant A and the
trellis B representation passed their predeclared local gates, then scored
0/12 and 0/30 respectively. The R18 B physical control remained healthy at
`.886` n=560 in the same invocation. This rules out an evaluator failure and
makes direct sequence-level optimization of the realized physical codes—not a
different local quantizer—the next justified experiment.

## What robustly worked

| mechanism | strongest controlled evidence | retained role |
|---|---|---|
| repetition penalty 1.20 | compressed `.620→.900`; BF16 `.680→.940`; R27 freezes the protocol | greedy reference, not a universal sampled optimum |
| calibrated GPTQ | exact B recipe RTN `.000→.860` | foundation of Bucket B |
| short2500 completion adaptation | C `.905→.916`; physical B `.787→.834` | retained source model |
| token-string embedding prediction | matched B `.814→.834` for 701,760 bytes | retained physical B component |
| exact lossless storage | 164.46 MB funded R13 W3/W4/W8 | enabling storage layer |
| activation-aware precision allocation | R13 C `.923` vs weight-MSE `.914` | useful within the same representation family |
| block-64 physical allocation | R14/R15 `.929/.930/.927`; R16 **`.932` physical** | robust C reference |
| teacher-distribution correction | hard `.850`, KL `.879`, mixed `.887`, JSD `.896` historically; R18 `.852` vs R13 `.880` at reset | useful training signal, but adapter frontier claim demoted |
| strict generation funnel | repeatedly rejects attractive proxy winners; R33 makes same-seed drift causal | deterministic greedy plus paired evidence; sampled policies require genuinely independent draws |
| single-process non-eager vLLM | R33 exact 100/100 response replay versus default 0/100 and 18 correctness flips | adopted greedy measurement contract |
| direct physical code serialization | four trained code maps restore exactly and remain at 1.6265 GB | infrastructure validated; tested optimizer rejected |

The common feature is alignment with an observed failure mode. GPTQ preserves
low-bit reasoning, short2500 reduces excessive chains, predictive embeddings
repair omitted input rows, and block allocation spends bytes where calibration
activations make errors consequential.

## What worked as infrastructure or diagnosis only

| mechanism | evidence | meaning |
|---|---|---|
| vocabulary restriction | no detectable output loss down to 30k | enables B; additional input rows no longer limit quality |
| entropy coding | zlib funds B; LZMA rescues AAAC size | physical eligibility, not an accuracy objective |
| GSQ four-level learning | improves parse/termination over cold 2-bit controls | local coherence without mathematical correctness |
| completion Fisher | mitigates a bad global allocation `.909→.925` | diagnostic signal, not a replacement allocator |
| answer-tail Fisher | R18 C `.946`, but R19 replication `.914` | best observed artifact, failed general rule |
| attention/GDN-only correction | R20 `.880` with truncation `.039` | structural termination hint, not total accuracy |
| stochastic frozen-grid projection | R22 seed2202 `.891` at 1.626488 GB | adapter-free representation proof, not robust selection |
| AAAC + LZMA | full model shrinks `1.692627→1.666741 GB` losslessly | outer-codec problem solved; quality premise rejected |

## What failed under the tested premise

| family | rounds | decisive evidence | disposition |
|---|---:|---|---|
| RTN at 3 bits | 2–8 | exact B recipe `.000` | use calibrated quantization |
| hard MLP sharing | 7–8 | factor 2/4 BF16 controls `.000` | closed without global progressive training |
| shared anchors + low-rank deltas | 10 | all probes 0/30 | closed |
| cold binary/ternary/2-bit PTQ | 11 | every A candidate 0/12 | closed |
| sparse residual and VQ PTQ | 11 | all A rows 0/12, including finished VQ | closed as training-free A |
| post-projection MLP LoRA | 12 | every A recovery row 0/12 | local recovery is insufficient |
| fixed Hadamard/gauge/sigma-delta | 12–13 | no matched improvement; A remains zero | closed in tested form |
| more B rows or attention bits under historical ceiling | 14 | best `.868` vs R13 `.879`; W10/W11 reject before generation | historical test closed; R34 reopens only under the explicit larger weight-file budget |
| local GSQ binary/ternary | 14 | in-band rows 0/12 | close local layer-MSE training for A |
| hard-target adapt then re-GPTQ | 15–16 | `.879` pre-GPTQ to `.841` physical, p=.011 | do not merge and requantize |
| power-of-two scales | 16 | `.923` vs raw `.932` | closed |
| fresh global C reallocation | 17 | `.932→.909`, p=.035 | freeze widths before adding bits |
| diagonal Fisher global allocation | 17 | best `.925` | closed as primary allocator |
| answer-tail allocator replication | 19 | `.914/.923/.927/.923` vs `.946` | mechanism not reproducible |
| more JSD rank/cache/tail tuning | 19–20 | best `.891/.886`; lower held-out loss can be worse | local adapter tuning saturated |
| deterministic frozen-grid projection | 21 | best `.870`; MLP changes zero codes at 4× | nearest rounding erases the body update |
| dual W4 adaptive codebooks | 21–22 | physical rows `.836–.861` despite 25–43% lower MSE | local reconstruction objective closed across grids |
| stochastic grid sampling | 22 | gain-1 seeds `.871/.891`; no monotonic gain effect | do not select a lucky seed |
| low-rank direct GPTQ code QAT | 25 | selected GDN `.910` gate, `.861` checkpoint vs R18 `.889` | close rank/radius/scope tuning of this proposal |
| final bounded tree screens | 25 | 12/14 fail; several large relative gains retain `.077–1.206` absolute NMSE | close failed premises; promote butterfly/sparse once |
| final physical A promotions | 26 | five legal 807–824 MB artifacts all 0/12, zero parse, full truncation | known local/PTQ tree exhausted; require a new global behavioral premise |
| bounded structured-subnet recovery | 30 | continuous JSD moves 3.40% of codes and improves proxy 37.3%, but loses to unrecovered width and R13 | close this offline-recovery recipe, not global distillation |
| identity OPD and prefix reliability | 31–33 | initial +24/1120 contracts to +6 with p=.637, then frozen R31 loses 484/560 to R13 493 | no robust adapter replacement; 3k-prefix contract closed |
| one-epoch full gold-SFT adapter | 33 | n=100 `.860` vs R13 `.900`, with longer responses and more truncation | exact recipe rejected |
| one-pair preference arms | 33 | 33 negatives minus 32 held-out IDs leaves one train pair; best `.8661` vs R13 `.8804` | invalid method-level negative; correct data/split/horizon before returning |

“Closed” is premise-specific. Direct discrete QAT is not the same experiment
as projecting a continuous LoRA update. Global sequence distillation is not
the same as fitting local codebooks. Learned permutation-aligned sharing is not
the same as mean-merging layers.

## What rounds 19–22 appeared to show before the reset

### 1. The two Round-18 frontiers have different confidence

The pre-reset reading was that B grouped-JSD approximately repeated: R18 `.896`,
R19 rank-8 `.891`, and R22's best adapter-free projection `.891`. Those are not
identical models and Round 27 now rejects the inference that they establish an
R18 artifact advantage. On frozen evidence R13 `.880` leads R18 `.852`, while
the B evaluator itself is non-exact. Only the high-.80 B regime survives; R13
is the robust control.

The C story is less stable. R18 answer-tail Fisher reaches `.946`, but R19's
independent tail, consensus, EOS, and tail-plus arms score
`.914/.923/.927/.923`. The exact artifact is valid; the allocator is not a
reproducible rule. R16 `.932` is therefore the robust C reference and R18 `.946`
the best observed candidate. Both belong in the submission bake-off.

### 2. Proxy improvements transfer only within narrow representation families

Activation-weighted error helped choose ordinary mixed precision at R13. It
did not justify changing the quantizer grid itself. Round 22 reduces selected
GDN distortion by up to 43.27%, yet every adaptive-codebook artifact loses.
Similarly, Round 20's lowest held-out JSD selected the significantly worse
MLP-only structure. A proxy may rank nearby variants only after the physical
representation and trained objective are held fixed.

### 3. Physical accounting must include entropy, but entropy is not semantics

Round 21's “zero-overhead” selectors changed code entropy enough to add roughly
66 MB after zlib. Round 22 fixes that with LZMA and proves the restored tensor
payload is unchanged. Accuracy still falls. This cleanly distinguishes three
questions that future work must answer separately:

1. does the nominal representation fit;
2. does the serialized physical artifact fit;
3. does the reconstructed model generate correct mathematics?

Passing one is not evidence for the next.

### 4. Realized discrete weights matter more than unbiased expectation

Stochastic projection changes codes in MLP, GDN, and full attention, unlike
nearest rounding. Code counts scale linearly with gain, but accuracy does not.
At equal gain and almost identical change counts, seeds 2201/2202 score
`.871/.891`. A model is evaluated once as one realized code map, not as an
expectation over maps. Any return to this route must train or optimize the
actual discrete codes against teacher sequence behavior.

### 5. Evaluation variance is now an experimental variable

Round 21's exact no-change control scores `.843` versus the same historical
body at `.879`. Two artifacts with identical changed codes differ by 1.3
points. Round 22's equal-gain stochastic seeds differ by 2 points. Paired tests
help, but comparisons across different generation runs are not pure weight
effects. Submission selection must use one frozen evaluator, matched datasets,
fixed seeds/settings, and all official protocols.

## Historical submission-eve recommendation

Do not train or invent another model before tomorrow's submission. The next
round should be operational and immutable:

1. create `../checkpoints/CHECKPOINT-7.md` covering rounds 19–22 and freeze this retrospective;
2. create `../weekly/WEEKLY-CHECKPOINT-2.md` separately for the actual submission;
3. predeclare the retained B/C candidate roster before opening any final
   holdout or alternate evaluation;
4. evaluate every roster member through all three official evaluation modes
   with identical settings;
5. choose on matched evidence, not the historical maximum;
6. package, reconstruct, hash, smoke-test, upload, and record exact Git/HF URLs
   and submission receipt;
7. retain a fallback artifact until the submitted repository is independently
   reconstructed from a clean checkout.

The initial technical favorites were R18 B `.896`, R18 C `.946`, and robust R16
C `.932`; R13 B `.879` was the clean fallback. Round-22 seed2202 `.891` is
scientifically interesting but was correctly deleted under the no-frontier
retention rule; it should not be regenerated merely to chase one historical
point estimate unless the adapter-free format is operationally required.

## Round 23 matched submission bake-off

Matched reevaluation confirms B more clearly than C. R18 grouped-JSD scores
`.871` versus R13 `.850` on checkpoint, preserving almost the same relative
gap as the historical `.896/.879` comparison even though both absolute scores
fall. Their 2026 holdouts tie. The soft-teacher residual is therefore retained
as the 20% protocol choice, with a modest rather than decisive effect.

This paragraph records the Week-2 decision, not the current research verdict.
Round 27 subsequently reverses the frozen B ordering to R13 `.880` versus R18
`.852` and exposes non-exact B replay; the adapter is no longer the robust
control.

C exposes a selection-distribution conflict. The already-submitted Week-1
artifact wins checkpoint `.929` versus `.918/.918`, but R18 wins holdout `.603`
versus `.524/.492`; its 8/1 paired advantage over Week-1 is significant
(`p=.039062`). The result strengthens two earlier conclusions simultaneously:
generation variance is material, and R18's exact artifact may be unusually
good even though its allocator did not replicate. It does not justify claiming
answer-tail Fisher as a robust method.

The frozen checkpoint rule selects Week-1 C, while cross-year evidence favors
R18 C. This is now a policy decision, not another experiment. Any override
must be documented as post-holdout selection rather than laundering the
holdout into a supposedly sealed test.

## Post-submission research priorities

After Round 25, the known-space queue was deliberately only two items:

1. **Learned butterfly physical promotion.** Charge angles/metadata, expand one
   whole-model artifact, and stop at the first failed coherence tier.
2. **Succinct sparse-residual physical promotion.** Charge binary codes,
   positions, dictionary values and scales; stop at the same early funnel.

The current direct-code parameterization is not item three. Repeating its
rank, radius, seed or tail weighting would be local optimization after a
negative n=560 result. A later return to discrete training must introduce a
new global parameterization or long-horizon validation objective.

If both promotions fail, the known trees are exhausted under the project's
predeclared definition. The next genuine gain must then originate in a new
method that trains the compressed model's global recurrent behavior, rather
than another imported local reconstruction loss.

Round 26 is the single implementation of both items. It does not broaden the
queue: uniform versus activation weighting and magnitude versus sensitivity
selection are matched causal controls inside the same physical promotion, and
the hybrid is permitted only after both individual families show correctness.
Both items fail their first coherence tier, so this historical queue is now
empty.

## Round 26: the proxy-to-coherence boundary

Round 26 closes both promotions decisively. Its scalar control and four
promoted artifacts all fit the 840 MB band and restore successfully. The local
bridge is not weak: learned butterfly improves representative held-out
activation MSE by 42.85%, while the best fixed-rate sparse residual improves it
by 68.95%. Yet every model scores 0/12, parses nothing, truncates every problem,
and emits the full 32,768 tokens.

Three conclusions follow. First, this A regime has a coherence threshold that
smooth local distortion metrics do not measure. Second, activation-aware
selection is not the missing ingredient: it improves representative outputs
and changes compressed entropy, but not behavior. Third, composition is not
earned merely because two local mechanisms pass independently; neither family
crosses the minimum correctness condition, so skipping the hybrid prevents a
misleading interaction search.

The negative result closes the known local/PTQ tree under its predeclared rule.
The next useful experiment must optimize global compressed-model trajectories,
recurrent state, or another genuinely new behavioral object. A new transform,
exception budget, seed, rank, or decoding setting would be local optimization
of a failure mode that is now reproduced five ways.

## Round 35: reconstruction is not behavior

Round 35 gives the cleanest negative evidence against another local correction
sweep. Exact replay removes runtime drift. Learned AutoRound is genuinely
healthier than its RTN control, yet its +3/560 reused-set lead becomes -1/280
on confirmation and -4/60 on hard65. Embedding W8 exactly ties R34. The paired
and tail residuals significantly regress despite using complete contexts and
moving nearly the whole body. Their target predicts instantaneous linear
outputs, not the recurrent state/policy distribution produced after thousands
of autoregressive steps.

The round also exposes a data failure: R34 solves 375 of 384 training rollouts,
leaving nine negatives. A correct-base guard cannot learn failure repair from
that population. This does not reopen early-prefix LoRA variants; it says a
future behavioral learner needs a deliberately hard, disjoint edge pool and
native final-window/recurrent-state credit.

Finally, the development aggregate is unevenly saturated. MATH-500 is 475/500
and supplies 89% of rows, while AIME/HMMT is 32/60. Optimizing the aggregate can
select tiny MATH fluctuations while hiding the actual hard frontier. Round 36
therefore separates sampling-policy robustness, architecture attribution and
post-nomination hard evaluation instead of adding another reconstruction loss.

## Round 36: the reused aggregate selects the wrong architecture

Round 36 makes the Round-35 saturation diagnosis empirical. The early-depth
graft gains two paired answers over R34 on the reused neutral-T1 checkpoint,
yet loses 20 paired answers on post-nomination RIMO-N335 (`p=.01193`). Its
fresh truncation rises from 152/335 to 181/335 even though its accuracy among
finished responses is slightly higher. The relevant compression damage is
therefore a shift into nonterminating trajectories, not uniformly worse
mathematical answers.

Local architecture scores also fail as selectors. Activation-best, layer-best
and Viterbi-coherent paths collapse to existing physical parents, while the
MLP-only graft is the weakest distinct arm. The GDN-only graft is the one
unresolved exception: under neutral T1 it reaches 498/560 versus R34's 491 and
cuts truncations 54→41, but the predeclared composite weights Qwen-card sampling
equally and nominates `x_early`. Because only that nominee sees RIMO, it would
be false to close `x_gdn` on fresh data.

The policy comparison itself is large. Qwen-card temperature-one sampling
raises every reused-set model and roughly halves truncation relative to neutral
T1. This means “temperature 1” is not a complete deployment contract; top-p,
top-k and penalties can move more answers than the candidate deltas being
optimized. Future stochastic comparisons need the best available grader knob
specification, repeated draws for variance when affordable, and a hard
development distribution separate from the final post-selection audit.
