# Round `r10_extensive_ab`

- finished: 2026-08-10
- suite: Bucket-B grid at gate n=100 plus selected checkpoint n=560; Bucket-A
  capacity probes at n=30 with conditional gate n=100
- decoding: greedy, 32,768-token cap
- hardware: 2 × RTX 6000 Ada for evaluation; one selected Ada for decomposition
- status: **complete — B plateau measured; training-free A delta sharing closed**

## Why this round exists

Round 9 produced a real Bucket-B artifact at 1.664393 GB and 0.786 accuracy on
560 problems. It also localized the remaining loss: GPTQ codes are exact, while
118/660 evaluation prompts contain an omitted input token and the invalid
original-row control wins two of the first 30 problems. Bucket B therefore needs
more useful stored rows and a decoding retune, not another quantizer change.

Bucket A has a different problem. Hard MLP tying scored zero even at BF16 because
it erased the distinction between layers. Two primary research results motivate
the next probe:

- [Basis Sharing](https://arxiv.org/abs/2410.03765) represents matrices across
  layers with shared SVD bases and layer-specific coefficients, and reports its
  largest advantage at high compression ratios.
- [DeltaLLM](https://arxiv.org/abs/2501.18596) represents subsequent blocks as
  shared weights plus low-rank difference matrices. Its recovery stage uses only
  roughly 30–40 million tokens, small relative to our existing trace budget.

The common idea is the important part: share bulk storage while retaining a
small layer-specific residual. Round 10 measures the quality of that
initialization before committing to recovery training.

## Phase 1–3 — Bucket B

### Physical artifacts

| tag | stored rows | selection | purpose |
|---|---:|---|---|
| `b1_pf30` | 30,000 | every train-problem token first, then total trace frequency | isolates row ranking versus Round 9 |
| `b2_pf36` | 36,000 | same | spends almost all of B's measured 18.0 MB headroom |

Both preserve original tokenizer ids, exact GPTQ codes and scales, zero-fill
omitted rows, and fixed output suppression. Keep-sets use only disjoint verified
MATH-training traces. Evaluation prompts are used only for post-selection
coverage measurement.

Each artifact must pass all of these before evaluation:

1. actual bytes below the conservative 1.6824 GB ceiling;
2. exactly 30,000 or 36,000 unique original token ids;
3. GPTQ code-capture error exactly zero;
4. maximum packing error at most 0.02.

### Full gate matrix

Both physical artifacts run at repetition penalties 1.15, 1.20 and 1.25: six
n=100 gates in total. This deliberately measures the interaction instead of
retuning only whichever vocabulary happens to look best at the old setting.
Winner selection is deterministic: accuracy, then parse rate, lower truncation,
accuracy when finished, and finally proximity to 1.20. The selected physical
artifact alone runs the n=560 checkpoint suite.

Questions answered:

1. Does problem-first selection recover input coverage at the same 30k size?
2. Does spending the remaining band headroom on 6k rows improve accuracy?
3. Did the optimum repetition penalty move after physical vocabulary omission?
4. Does the best gate choice survive the broader checkpoint tier?

### Bucket-B results

| artifact | rp | n | accuracy | parse | truncation | acc \| finished | mean tokens |
|---|--:|--:|--:|--:|--:|--:|--:|
| 30k problem-first | 1.15 | 100 | 0.790 | 0.850 | 0.210 | 1.000 | 15,448 |
| 30k problem-first | **1.20** | 100 | **0.800** | 0.830 | 0.180 | 0.976 | 14,000 |
| 30k problem-first | 1.25 | 100 | 0.670 | 0.770 | 0.240 | 0.882 | 14,565 |
| 36k problem-first | 1.15 | 100 | 0.760 | 0.840 | 0.210 | 0.962 | 15,339 |
| 36k problem-first | **1.20** | 100 | **0.810** | 0.860 | 0.180 | 0.988 | 13,557 |
| 36k problem-first | 1.25 | 100 | 0.740 | 0.850 | 0.140 | 0.860 | 13,348 |
| selected 36k | **1.20** | **560** | **0.787** | 0.846 | 0.179 | 0.957 | 12,589 |

The selected artifact is 1,680,036,274 bytes, leaving 2,363,726 bytes below the
conservative B ceiling. Adding 6,000 rows costs 15,648,000 bytes and improves
prompt-token coverage from 99.2508% to 99.3803%; fully covered prompts rise only
542 → 552 of 660.

The apparent gate improvement does **not** survive the checkpoint tier. Round
9 B0 scored 0.786 and Round 10 B2 scores 0.787: one additional correct problem
out of 560, far below the noise floor. Truncation improves 0.198 → 0.179 and mean
length falls 12,918 → 12,589, but parse and accuracy-when-finished fall enough to
cancel it. More embedding rows are no longer the leading B lever.

The penalty sweep is decisive. At B2, rp=1.25 lowers truncation by four points
against rp=1.20 but drops accuracy-when-finished 0.988 → 0.860. The model is not
merely shortened; its completed reasoning is damaged. Keep rp=1.20.

## Phase 4 — Bucket A

Each follower MLP matrix is initialized as

`W_follower ≈ W_group_anchor + rank_r(W_follower − W_group_anchor)`.

The approximation uses randomized SVD in FP32. The expanded BF16 checkpoint is
evaluated normally by vLLM; the build report separately counts the compressed
shared-basis-plus-delta representation. No quantization, vocabulary trimming or
training is mixed into this phase, so it measures structural capacity alone.

| probe | role |
|---|---|
| factor 2, rank 64 | gentle positive control: can deltas reopen a setting where hard sharing was 0? |
| factor 8, rank 64 | target sharing factor with generous layer-specific capacity |
| factor 8, rank 32 | rank interpolation |
| factor 8, rank 16 | size-relevant low-rank endpoint |

All four run the same first 30 gate problems at rp=1.20. Any factor-8 probe at
or above 0.20 accuracy automatically expands to the full n=100 gate before its
temporary 9 GB checkpoint is deleted.

### Bucket-A results

| factor | rank | represented dense-MLP fraction | mean relative weight error | n | accuracy | parse | truncation |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 2 | 64 | 0.5765 | 1.3627 | 30 | **0.000** | 0.033 | 0.567 |
| 8 | 64 | 0.2437 | 1.3561 | 30 | **0.000** | 0.000 | 1.000 |
| 8 | 32 | 0.2312 | 1.3746 | 30 | **0.000** | 0.000 | 1.000 |
| 8 | 16 | 0.2250 | 1.3843 | 30 | **0.000** | 0.000 | 1.000 |

This closes the training-free anchor-plus-additive-delta initialization. Even
factor 2/rank 64 finishes 43% of problems and gets none correct, so its failure
is reasoning, not only termination. At factor 8 every variant truncates all 30
problems. Quadrupling rank 16 → 64 barely reduces error, showing that raw
cross-layer MLP differences have a slowly decaying spectrum in the current
neuron coordinates. Do not spend another round merely increasing rank.

This is a capacity curve, not a submission. Its flat-zero result rejects this
untrained parameterization before recovery compute. It does not prove that a
progressively trained or permutation-aligned shared model is impossible, but it
raises the bar: any retry must change the initialization and train at factor 2
before attempting factor 8.

## Round conclusion

Round 10 is a good checkpoint boundary because it converts two open questions
into stable constraints:

1. Bucket B has plateaued at about 0.787 under vocabulary and repetition-penalty
   tuning. The next work must decouple input/output vocabulary or change the
   weights' verbosity; adding rows and increasing rp are exhausted.
2. Bucket A cannot use hard sharing or raw low-rank follower deltas without
   training. The next serious branch is extreme low-bit PTQ/QAT, with trained
   sharing retained only as a smaller feasibility pilot.

## Runtime and disk expectation

On two RTX 6000 Ada GPUs, budget approximately **4–7 hours** end to end. Round
9's observed throughput puts the six n=100 gates plus the n=560 confirmation at
about 2.3 hours; the remaining range covers artifact packing, four SVD builds,
four n=30 probes, and any automatically promoted factor-8 gates. The SVD builds
use only the first requested GPU. The runner is fully resumable from merged
summaries. It keeps the two ~1.7 GB compressed
artifacts only until selection, copies small reports into the round directory,
then retains the winner and deletes the loser. Expanded ~9 GB evaluation
checkpoints and incomplete rebuildable outputs are deleted after their result is
safe. Start with at least 30 GB free; 45 GB is recommended.

## Run

```bash
git pull
conda activate eai
unset CUDA_VISIBLE_DEVICES
./scripts/run_round10.sh 2,3 data/traces.jsonl
```

When it finishes, paste the complete `ROUND 10 EVIDENCE` block printed by the
runner. If the terminal buffer is lost, regenerate the same compact block with:

```bash
python scripts/20_collect_round10.py
```
