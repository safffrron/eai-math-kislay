# Round `r10_extensive_ab`

- built: 2026-08-10
- suite: Bucket-B grid at gate n=100 plus selected checkpoint n=560; Bucket-A
  capacity probes at n=30 with conditional gate n=100
- decoding: greedy, 32,768-token cap
- hardware: 2 × RTX 6000 Ada for evaluation; one selected Ada for decomposition
- status: **built — awaiting Pandu results**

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

This is a capacity curve, not a submission. A useful signal authorizes a
DeltaLLM-style recovery pilot on the existing verified math traces; a flat-zero
curve rejects this anchor-plus-additive-delta parameterization before spending
training compute.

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
