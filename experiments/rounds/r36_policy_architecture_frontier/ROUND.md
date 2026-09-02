# Round 36 — policy-matched architecture frontier

Status: **BUILT, UNRUN**. Designed 2026-09-01 after Round 35.

The retained target is R34: 507/560 deterministic, 261/280 confirmation and
34/60 at 65k. R35 AutoRound-200 was +3 on the reused checkpoint but -1 on
confirmation and -4 on the hard termination suite. Round 36 does not call that
a frontier.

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
