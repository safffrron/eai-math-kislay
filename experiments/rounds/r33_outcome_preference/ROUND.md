# Round 33 — deterministic outcome-preference trajectory repair

Status: **COMPLETE — measurement frontier moved; model frontier unchanged**

Round 32 closed the broad reliability-weighting branch without moving the
matched frontier. More importantly, its raw generations exposed two different
failure mechanisms that the 3,072-token reverse-KL objective could not address:
long decoding attractors that reach 32k/65k, and finished but confidently wrong
proofs. Nominally equivalent greedy vLLM invocations also flipped 54–62 answers
out of 560. Round 33 first audits that measurement instability, then moves from
token imitation to verifier-grounded chosen/rejected trajectory preferences.

## Research basis and non-claims

The [vLLM reproducibility guide](https://docs.vllm.ai/en/v0.15.0/usage/reproducibility/)
documents offline reproducibility with V1 multiprocessing disabled and limits
the guarantee to the same hardware and software. Round 33 measures the default,
that documented single-process mode, eager execution, request serialization,
and a seed-only change. It does not assume any switch succeeds.

[DPO](https://arxiv.org/abs/2305.18290) turns preference learning into a direct
classification loss. [SimPO](https://arxiv.org/abs/2405.14734) removes the
reference model and uses length-normalized sequence likelihood, which makes it
the practical fit for a 4B model on 48 GB GPUs. [ORPO](https://arxiv.org/abs/2403.07691)
supports testing preference pressure with an explicit chosen-response anchor.
[Neural text degeneration with unlikelihood training](https://arxiv.org/abs/1908.04319)
motivates a separate penalty on repeated rejected continuations. DAPO's
[overlong reward shaping](https://arxiv.org/abs/2503.14476) supports treating
termination as a first-class signal rather than another parser error.

These are project-native bridges, not faithful reproductions of DPO, SimPO,
ORPO, DAPO, or an RL system. The base is already quantized; the learner is a
charged rank-8 residual; the preference pairs are produced by the project's
math verifier; and training remains bounded to 8,192 tokens. A positive result
earns a later full-context or online implementation.

## Measurement audit

The immutable R13 artifact is replayed under five comparisons:

1. default vLLM, same seed twice at n=100;
2. `VLLM_ENABLE_V1_MULTIPROCESSING=0`, same seed twice at n=100;
3. the deterministic-mode first run versus seed 3302 at n=100;
4. deterministic plus eager execution, same seed twice at n=30;
5. deterministic plus `max_num_seqs=1`, same seed twice at n=30.

Every comparison records exact response equality, correctness flips, left/right
wins, and token-count drift. All subsequent Round-33 rollout and evaluation
runs use documented single-process vLLM mode, but still retain two matched
seeds; the audit is evidence, not a license to discard replication.

## Preference population

- Freeze all 685 verified training problems; evaluation prompts never enter training.
- Generate two fresh R13 rollouts using the deployed policy: greedy,
  repetition penalty 1.20, retained 30k vocabulary, and 32,768 output tokens.
- Use the existing verifier-correct trace as `chosen` and each incorrect R13
  generation as `rejected`. Correct student outputs are not manufactured into
  negative examples.
- Label failures as `finished_wrong`, `truncated_search`, or
  `truncated_loop`; duplicate rejects are removed. Failures reproduced in both
  rollouts and loops receive larger route weights only in the routed arm.
- Freeze pair and anchor SHA-256 hashes before training.

## Six-arm causal matrix

All arms use R13 plus a physically charged rank-8 adapter, one epoch, the same
30k scoring vocabulary, 8,192-token sequences, and held-out example IDs.

| candidate | only changed premise |
|---|---|
| `sft_gold_r8` | Positive-only SFT on verified correct traces; establishes whether preference negatives are necessary. |
| `simpo_full_r8` | Reference-free length-normalized chosen/rejected preference across all available response positions. |
| `simpo_boundary_r8` | Score the first 256 and last 768 available response positions, shifting supervision away from the old 3k-prefix contract. |
| `simpo_anchor_r8` | Add chosen-response NLL to boundary SimPO, separating correction from merely suppressing a bad trace. |
| `simpo_unlikelihood_r8` | Add token unlikelihood only at repeated six-gram positions in loop rejects. |
| `simpo_routed_r8` | Compose boundary SimPO, chosen anchor, loop unlikelihood, stable-failure weighting, and a light global gold anchor. |

The full arm is a breadth control; boundary, anchor, and unlikelihood form a
causal depth chain. The routed composition is tested only after each ingredient
has its own arm, so a positive result remains interpretable.

## Promotion and evaluation

- All six candidates are physically validated and receive n=30 coherence runs.
- No candidate is eliminated at n=30. All six and both immutable controls run
  twice at n=100.
- Repeated n=100 selects three candidates for repeated n=560; selection uses
  accuracy, parse, truncation, mean tokens, then lexical order.
- R13 and frozen Round-31 identity run twice at n=560. The top candidate then
  receives the 65,536-token hard-tail set beside both controls.
- A new robust frontier requires improvement over both matched controls without
  a clear hard-tail reversal. Training validation never promotes an arm.

## Runtime, GPU use, resume, and retention

The 89-stage runner uses every supplied GPU. Independent training arms occupy
one physical GPU each in parallel waves; every generation run shards across all
supplied GPUs at `.92` vLLM memory utilization. The longest work is the two
685-problem 32k rollout populations and repeated n=560 evaluation. On two RTX
6000 Ada GPUs, plan for roughly 18–36 hours, with actual response length the
largest uncertainty. Progress and ETA update at stage boundaries; the heartbeat
is every 30 minutes.

Rerunning the same command resumes from physical outputs. Adapters, package
reports, preference hashes, selections, and generations are retained. Expanded
BF16 restores are deleted only after final evidence collection.

## Commands

```bash
cd ~/projects/eai-math-kislay
git pull
conda activate eai
unset CUDA_VISIBLE_DEVICES

./scripts/setup_round33.sh
./scripts/run_round33.sh 2,3 data/traces.jsonl
```

## Final result and post-run audit

Round 33 completed 89/89 stages in 14h06m with no diagnostics. Default vLLM
same-seed replay matched 0/100 responses and flipped 18 correctness outcomes.
Disabling V1 multiprocessing produced 100/100 exact replay; changing the seed
at temperature zero was also exactly identical. All later rounds therefore use
single-process, non-eager vLLM for greedy comparisons and do not pool duplicate
seed runs as independent evidence.

R13 remains the deterministic Bucket-B frontier at 493/560 (`.8804`). Frozen
R31 scores 484/560, and promoted full/unlikelihood/routed candidates score
474/485/481. At 65k the selected unlikelihood arm loses 25/60 to R13's 29/60
and worsens length, truncation, parsing, and accuracy conditional on finishing.

The intended preference test was not valid at scale. Deterministic rollouts
left only 33 unique negatives. Asking for 48 validation examples held out 32
problem IDs, so the four pure preference arms trained on one pair and selected
step 1. The routed arm was one pair plus 653 light SFT anchors. Different arm
seeds selected different sole training pairs, and 8,192-token prefix truncation
usually hid the actual 32k loop tail. The exact gold-SFT recipe is negative,
but SimPO, DPO, boundary credit, and loop unlikelihood remain open.

Exact evidence and the corrected interpretation are frozen in
[`archived-summary.json`](archived-summary.json) and
[`docs/checkpoints/CHECKPOINT-15.md`](../../../docs/checkpoints/CHECKPOINT-15.md).
