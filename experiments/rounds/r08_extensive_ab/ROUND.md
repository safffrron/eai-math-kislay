# Round `r08_extensive_ab`

- finished: 2026-08-09 (5 h 38 min total)
- suite: `gate`, n=100, max_new_tokens 32,768
- decoding: greedy, repetition_penalty 1.20
- hardware: 2 × RTX 6000 Ada for data-parallel generation/evaluation
- methods: Math-CoT calibrated GPTQ, vocabulary masking, BF16 MLP sharing controls

## Calibration pool

The base model sampled four traces for each of 763 disjoint MATH-training
problems. It produced 685 verified-correct traces (89.8% yield): approximately
3.41 M selected tokens, mean length 4,976 and median about 3,830. The selected
trace was 60% as long as the problem's longest sample, i.e. a 40% reduction.
The two shards completed in 110 and 99 minutes. The shutdown-time vLLM errors
occurred after both files were completely written and are non-fatal.

## Results

Sizes below are analytic submission-recipe sizes. The diagnostic GPTQ folders
are larger because components not packed by GPTQ remain stored as BF16; see the
artifact caveat below.

| experiment | target GB | accuracy | truncation | acc \| finished | mean tokens |
|---|--:|--:|--:|--:|--:|
| GPTQ `m3l16a16e16`, GAR | 4.766 | 0.870 | 0.090 | 0.956 | 11,716 |
| GPTQ `m3l16a16e16`, desc_act | 4.766 | 0.870 | 0.070 | 0.925 | 12,119 |
| **GPTQ `m3l4a8e8`, GAR** | **2.357** | **0.910** | **0.070** | **0.978** | **11,187** |
| GPTQ `m3l4a6e4`, GAR | 1.966 | 0.860 | 0.130 | 0.989 | 13,965 |
| **GPTQ `m3l3a8e8`, GAR** | **2.232** | **0.860** | **0.120** | **0.977** | **12,584** |
| healthy C + 65,536-token mask | 2.616 projected | 0.920 | 0.070 | 0.978 | 10,964 |
| healthy C + 49,152-token mask | 2.595 projected | 0.920 | 0.080 | 0.989 | 11,428 |
| healthy C + 32,768-token mask | 2.573 projected | 0.930 | 0.080 | 1.000 | 11,314 |
| **healthy C + 30,000-token mask** | **2.569 projected** | **0.950** | **0.050** | **1.000** | **11,097** |
| BF16, 2× MLP sharing, mean init | 6.430 | 0.000 | 0.760 | 0.000 | 27,216 |
| BF16, 2× MLP sharing, first init | 6.430 | 0.000 | 0.230 | 0.000 | 7,948 |
| BF16, 4× MLP sharing, mean init | 5.439 | 0.000 | 0.300 | 0.000 | 26,120 |

The packed diagnostic checkpoint folders were 5.4 GB for MLP-only GPTQ,
3.7 GB for `m3l4a8e8`/`m3l4a6e4`, and 3.6 GB for `m3l3a8e8`.

## What this round establishes

1. **The 3-bit cliff was an RTN artifact.** Exact recipe `m3l3a8e8` moves from
   0.000 under RTN to 0.860 under calibrated GPTQ. This is a method effect far
   beyond the ±5-point gate noise floor.
2. **Bucket B has a concrete composition.** GPTQ `m3l3a8e8` plus a 30k
   vocabulary projects to **1.663928 GB**, 18.5 MB below the conservative
   1.6824 GB ceiling. The component tests suggest roughly 0.86 accuracy, but
   interactions require building and evaluating the composed artifact.
3. `m3l4a6e4` + 30k projects to 1.677957 GB, only 4.4 MB below the ceiling,
   with the same 0.860 accuracy and worse truncation. It is not the first B
   candidate.
4. **No measurable vocabulary loss down to 30k.** The 0.920–0.950 spread is
   inside n=100 noise and is not evidence that trimming improves accuracy.
5. **Naive sharing is independently dead.** It scores zero even before
   quantization. Initialization changes the failure signature, not correctness;
   any future sharing attempt must include recovery training from the outset.
6. GAR and desc_act tie on accuracy. GAR remains the simpler deployment choice;
   the small termination differences are unresolved at n=100.

## Artifact caveat and next gate

Neither half of the proposed B submission exists yet as a shipping artifact.
The vocabulary experiment masks logits without slicing/remapping the tokenizer
and tied embedding. The GPTQ diagnostic folders leave non-GPTQ components in
BF16 storage. Round 9 must build the physical 30k tokenizer/embedding and the
real compressed/decompression representation, compose it with GPTQ
`m3l3a8e8`, verify byte size, and then evaluate the composition. Until that
passes, bucket B is **mechanism-solved, artifact-pending**.
