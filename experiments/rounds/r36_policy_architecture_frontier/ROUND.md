# Round 36 — policy-matched architecture frontier

Status: **COMPLETE — NO FRONTIER**. Designed 2026-09-01; completed 2026-09-03
in 48.1 hours (94/94 stages) on two RTX 6000 Ada GPUs.

The retained target is R34: 507/560 deterministic, 261/280 confirmation and
34/60 at 65k. R35 AutoRound-200 was +3 on the reused checkpoint but -1 on
confirmation and -4 on the hard termination suite. Round 36 does not call that
a frontier.

## Final result

The predeclared three-policy composite nominated `x_early`, the exact graft
that takes AutoRound-200 entries in layers 0–15 and R34 entries in layers
16–31. It was a false frontier. On the reused 560 rows it gained two paired
answers over R34 under neutral temperature-one sampling. On genuinely fresh
RIMO-N335 it gained 19 but lost 39: **129/335 versus R34's 149/335**, net
`-20`, exact McNemar `p=.01193`. It also lost the historical 63-row recheck
23/63 to 28/63. No Round-36 candidate is promoted; R34 remains retained.

The physical screen itself was informative. `x_gdn`, `x_late`, `x_early` and
`x_mlp` were the four distinct survivors. `x_full`, the per-matrix activation
selector, per-layer selector and Viterbi path all reproduced an existing
physical parent and were correctly marked `DUPLICATE`. Local reconstruction
scores therefore failed even to define a distinct expert path for three of the
learned selectors.

### Main n=560 policy matrix

| candidate | det acc | neutral T1 acc | Qwen T1 acc | neutral trunc | Qwen trunc | composite |
|---|---:|---:|---:|---:|---:|---:|
| R34 | .9054 | .8768 | .9071 | .0964 | .0482 | .8946 |
| AutoRound-200 | **.9107** | .8875 | **.9196** | .0946 | .0464 | **.9050** |
| `x_gdn` | .8964 | **.8893** | .9071 | **.0732** | **.0357** | .8979 |
| `x_late` | .8964 | .8768 | **.9196** | .1036 | .0500 | .8979 |
| `x_early` | .9000 | .8804 | .9161 | .1000 | .0589 | **.8986** among grafts |
| `x_mlp` | .8875 | .8446 | .9036 | .1357 | .0732 | .8768 |

AutoRound-200 led all models on the reused composite, but it was a control, not
a new graft. `x_early` narrowly led the challengers because Qwen and neutral
temperature-one policies were weighted equally. This distinction matters:
`x_gdn` was actually the strongest graft under the neutral TA proxy alone at
498/560 and truncated only 41 times, versus `x_early` at 493/560 and 56
truncations. Only the frozen nominee received the fresh audit, so Round 36
rejects `x_early` and the composite selection outcome; it does **not** claim
fresh evidence against `x_gdn`.

### Post-nomination hard audit

| model | RIMO correct | RIMO parse | RIMO trunc | contest correct | contest trunc |
|---|---:|---:|---:|---:|---:|
| R34 | **149/335 (.4448)** | **.5881** | **152/335 (.4537)** | **28/63 (.4444)** | **32/63 (.5079)** |
| AutoRound-200 | 146/335 (.4358) | .5493 | 165/335 (.4925) | 26/63 (.4127) | 34/63 (.5397) |
| `x_early` | 129/335 (.3851) | .5134 | 181/335 (.5403) | 23/63 (.3651) | 38/63 (.6032) |

The R34/AutoRound point difference is only three fresh answers and no paired
test for that comparison was present in the pasted evidence, so it is not
called significant. The `x_early` loss is much clearer and has the same sign
on the historical recheck. Pooling RIMO and the historical rows would be
misleading because the latter are not fresh.

### Failure mechanism

The new hard set is primarily a termination benchmark at the official 32k cap.
For R34, 150 of 186 incorrect RIMO responses were ordinary or heuristic-loop
truncations; 36 finished wrong. For AutoRound the split was 165/189 truncation
versus 24 finished wrong. For `x_early`, 181/206 failures truncated, 23
finished wrong and two finished without a parse.

`x_early` was actually slightly more accurate conditional on finishing than
R34 on both hard suites (`.838` versus `.803` on RIMO; `.920` versus `.903` on
contest63). It lost because 29 additional RIMO responses and six additional
contest responses failed to finish. The causal lesson is therefore not simply
"early layers know less math": replacing their quantizers destabilizes
long-horizon reasoning/termination even when completed solutions remain
strong. Geometry and combinatorics visibly dominate the bounded failure
examples, but the pasted excerpt is not a complete type table, so no
type-specific rate is inferred.

On the reused main set, Qwen-card sampling raised accuracy relative to neutral
T1 for every model and roughly halved truncation. For R34 it moved `.8768` to
`.9071` while truncation fell `.0964` to `.0482`; for `x_mlp` it moved `.8446`
to `.9036`. Thus the TA's still-undisclosed top-p, top-k and penalty settings
are not nuisance details. The `ta` row remains a transparent neutral proxy,
not a claim to reproduce every grader knob.

Finally, the exact McNemar value treats questions as paired observations but
each temperature-one response is only one stochastic draw. The fresh result is
strong enough to reject this artifact for promotion; repeated draws would be
needed to estimate the method-level loss magnitude independently of sampling.
The complete machine-readable interpretation is
[archived-summary.json](archived-summary.json).

## Why this round changes the search

Three problems in the previous search are addressed together:

1. The TA confirmed evaluation uses thinking mode, temperature 1 and 32,768
   output tokens. Most model selection used greedy plus repetition penalty 1.2.
   Every challenger now receives a neutral temperature-one proxy, the Qwen-card
   sampling policy, and the deterministic diagnostic at n=100. The TA did not
   disclose top-p/top-k/penalties, so `ta` is honestly labelled a proxy:
   T=1, top-p=1, top-k=-1, no repetition/presence penalty.
2. Qwen3.5 is a 24-GDN/8-full-attention hybrid. R35 fitted 168 matrices
   independently and regressed. Here, exact AutoRound-200 entries are grafted
   into R34 by causal region and depth with zero extra inference state.
3. The old 560 aggregate is 89% MATH-500 and R34 is already 95% there. After
   nomination is frozen, the winner and controls are evaluated on genuinely
   project-disjoint RIMO-N335. AIME 2026 and HMMT-February 2026 were already
   the Week-2 holdout; they receive a labelled second-seed robustness recheck
   and are never represented as fresh evidence.

## Eight challengers

| Candidate | AutoRound entries used |
|---|---|
| `x_mlp` | all MLP matrices only |
| `x_gdn` | all Gated DeltaNet matrices only |
| `x_full` | all full-attention matrices only |
| `x_early` | layers 0–15 |
| `x_late` | layers 16–31 |
| `x_actbest` | per matrix, lower held-out activation NMSE |
| `x_layerbest` | one quantizer per layer, lower normalized aggregate NMSE |
| `x_viterbi` | one quantizer/layer with a switch penalty for a coherent depth path |

The last three use only R35 validation/gold teacher states—no benchmark answers.
Each choice copies an exact physical GPTQ entry. Nonbody tensors and the 24k
vocabulary are hash-identical. A path identical to either parent is marked
`DUPLICATE` and not evaluated. This is an exploratory quantizer-crossover
algorithm, not a claim that Viterbi decoding or mixed quantizer selection is a
new mathematical primitive.

## Funnel and fresh evidence

- All valid candidates and R34/AutoRound controls: n=100 under `det`, `ta` and
  `qwen` policies.
- Freeze top four challengers by TA-proxy accuracy, Qwen-card and deterministic
  tie-breaks.
- Top four plus both controls: n=560 under deterministic and both temperature-one policies.
- Nominate by 40% neutral T1 + 40% Qwen T1 + 20% deterministic score, rejecting
  a challenger more than one deterministic point below R34.
- Only after nomination, freeze RIMO-N335 as the new hard audit. Run the
  nominee, R34 and AutoRound-200 on those 335 integer-answer Olympiad problems.
- Separately rerun the frozen 63-problem Week-2 AIME26/HMMT-Feb26 holdout with
  a second stochastic seed. This is historical robustness evidence, not a new
  holdout and not part of candidate nomination.

The final collector reports paired flips plus raw failure records. It separates
finished wrong answers, parse failures, ordinary truncations and probable
repetition loops, preserving problem, gold answer, parsed answer and bounded
response excerpts. The heuristic loop label is diagnostic, not an accuracy
metric or a replacement for reading `failure-analysis.json`.

## Run and resume

```bash
cd ~/projects/eai-math-kislay
git pull --ff-only
conda activate eai
unset CUDA_VISIBLE_DEVICES
./scripts/setup_round36.sh
./scripts/run_round36.sh 2,3 data/traces.jsonl
```

Use the same run command after any interruption. GPU IDs may change, but keep
the GPU count at two after the contract is frozen. The runner owns a process
lock, sends termination to its active child, verifies raw IDs and every
generation knob, reuses completed artifacts/evidence, and never accepts a
partial merged run. Detailed output is split by stage; the terminal prints at
stage boundaries and one heartbeat per 30 minutes.

There are 94 manifest stages including explicit skips. Expected useful work is
roughly 8 artifact builds, 30 n=100 policy evaluations, 18 n=560 evaluations
and 6 post-nomination evaluations: at most 14,274 problem-generations. Two RTX 6000 Ada
GPUs are used as independent evaluation shards at 92% vLLM memory. Packing and
proxy selection are CPU/single-GPU phases, so utilization is not continuous.
Budget **roughly 48–84 hours**, driven by stochastic long generations and the
hard RIMO set.

After completion:

```bash
python scripts/148_collect_round36.py collect | tee experiments/rounds/r36_policy_architecture_frontier/final-evidence.txt
```

Paste `final-evidence.txt`. The concise output is sufficient for numerical
analysis; keep `failure-analysis.json`, `archived-summary.json`, `data/r36` and
physical artifacts until the checkpoint is written.

Research basis: [Round-36 architecture note](../../../docs/research/QWEN35-ROUND36-ARCHITECTURE-NOTE.md),
[Quantization Meets Reasoning](https://arxiv.org/abs/2505.11574),
[RAC](https://arxiv.org/abs/2509.12464),
[RIMO](https://arxiv.org/abs/2509.07711), and
[MathArena](https://arxiv.org/abs/2605.00674).
