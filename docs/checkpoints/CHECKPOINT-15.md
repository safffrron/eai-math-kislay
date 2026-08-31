# Checkpoint 15 — Round 33 deterministic outcome audit

Date: 31 August 2026

Scope: vLLM replay isolation, deployment-policy failure collection, six charged
rank-8 outcome-preference arms, deterministic checkpoint evaluation, and a
post-run training-contract audit

Model: `Qwen/Qwen3.5-4B`

## Outcome

Round 33 completed 89/89 stages in 14h06m with no diagnostics. It produced the
project's strongest measurement result so far, but no model frontier. Setting
`VLLM_ENABLE_V1_MULTIPROCESSING=0` made a same-model greedy replay exactly
reproducible: 100/100 responses, correctness labels, and token counts matched.
Default vLLM instead matched 0/100 responses and flipped 18 correctness labels;
its nominally identical invocations scored 89/100 and 85/100. Eager execution
was still non-exact (15/30), while fully serialized requests were exact but
unnecessarily slow.

Future greedy research therefore uses single-process, non-eager vLLM. Changing
the seed at temperature zero changes nothing and is not an independent
replicate. A one-time exact replay check verifies the runtime contract; model
comparisons then use one deterministic generation per example plus paired
statistics.

## Deterministic model evidence

The two reported A/B runs have identical aggregate metrics. The explicit replay
audits establish exact response equality for their audited pairs; response-level
comparisons for every candidate pair were not included in the pasted evidence.
Seed changes under this greedy contract do not establish independent samples:
do not treat the repeats as an effective `n=1120`. Use one 560-problem run.

| model | correct | accuracy | parse | truncation | mean tokens |
|---|---:|---:|---:|---:|---:|
| R13 | **493/560** | **.8804** | **.9696** | **.0518** | 7,939 |
| frozen R31 identity | 484/560 | .8643 | .9357 | .0750 | 8,216 |
| SimPO unlikelihood | 485/560 | .8661 | .9571 | .0571 | **7,808** |
| SimPO routed | 481/560 | .8589 | .9250 | .0821 | 8,664 |
| SimPO full | 474/560 | .8464 | .9464 | .0679 | 8,150 |

The selected unlikelihood arm also loses on every checkpoint component: AIME25
15/30 versus 16/30, HMMT Feb25 10/30 versus 12/30, and MATH-500 460/500 versus
465/500. At 65,536 tokens it falls to 25/60 (`.417`) versus R13's 29/60
(`.483`), generates 1,749 more tokens on average, truncates more, and has lower
accuracy even conditional on finishing. R13 remains the Bucket-B incumbent.

The frozen R31 adapter also falls below R13 under the deterministic contract,
484/560 versus 493/560. This completes the retreat from Round 31's provisional
gain: Round 32 reduced it to a statistically weak six-answer difference under
unstable execution, and Round 33 removes that execution variance and reverses
the ordering.

## Preference population was too small

R13 solved 652/685 training prompts in each deterministic greedy rollout. The
second population added no unique negatives: all 33 were duplicates, leaving
15 loops, 15 finished wrong answers, and three truncated searches. The pasted
population report proves negative-response duplication, not a bytewise audit of
all 685 correct and incorrect response strings.

More importantly, the trainer asked for 48 validation example IDs. Its helper
held out `min(48, 33-1)=32`, so each pure preference arm trained on exactly
**one pair** and validated on 32. Full, boundary, anchor, and unlikelihood arms
all selected optimizer step 1. Different seeds also selected different sole
training pairs, confounding the intended objective comparison. The routed arm
combined one pair with 653 low-weight gold anchors and was predominantly an SFT
experiment.

The trainer now fails before model loading when fewer than 32 unique training
examples remain or validation exceeds 20%; it prints and records the population
audit. The original split can only be recreated with the explicit
`--allow-historical-small-population` flag. This guard prevents recurrence; it
does not repair the insufficient R33 dataset or its prefix-only supervision.

The horizon contract was also still wrong. Responses were truncated to their
first 8,192 tokens before scoring. “Boundary” therefore meant the end of that
prefix, not the actual answer or loop tail of a 32k failure. Loop
unlikelihood could miss the region that caused the failure.

## What is and is not closed

Round 33 closes:

- nondeterministic default vLLM as the research comparison protocol;
- temperature-zero seed changes as a source of replication;
- the exact one-epoch 685-anchor gold-SFT recipe, which scores only `.860` at
  n=100 and worsens output length;
- R31 and every Round-33 artifact as replacements for R13.

It does **not** close SimPO, DPO, boundary credit, chosen anchoring, loop
unlikelihood, or outcome-routed repair. Those mechanisms did not receive a
meaningful population or actual failure-tail supervision.

## Big-picture reset for Week 4

The repository audit found two higher-leverage omissions.

First, Round 27 resolved the official HF BF16 weight files to 9,319,828,096
bytes. The later TA clarification defines a target as a fraction of the
“original checkpoint.” Under the conservative weight-file interpretation, the
20% ceiling is 1,863,965,619 bytes, not the project's historical
1,682,400,000-byte text-only ceiling. That reopens 181,565,619 bytes and makes
Round-14 W10/W11 artifacts fit that interpretation; neither was ever evaluated. This assumption
must be shown explicitly in every Week-4 artifact report.

Second, the learning program has been data-starved. Recover-LoRA uses roughly
10k synthetic samples; AQLM's global fine-tuning uses millions of tokens; the
project repeatedly reused 685 traces, and deterministic R13 now supplies only
33 negatives. A future outcome-repair round must create a disjoint edge pool,
draw stochastic verifier-scored rollouts, preserve correct base behavior with a
trust region, hold out at most 20%, and train on the true late/final window.

Round 34 changes one premise at a time: it first spends the now-supported
physical checkpoint budget through deterministic mixed W3/W4 allocation. The
corrected large-population learning lane follows only after the capacity result
is known, so a gain remains attributable.

Machine-readable evidence is frozen in
`experiments/rounds/r33_outcome_preference/archived-summary.json`.
