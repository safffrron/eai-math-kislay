# Round `r12_learned_cross_band`

- initial design: 2026-08-10, before Round-11 evidence
- scope: all three size buckets, with learned termination/recovery as the shared intervention
- hardware: one RTX 6000 Ada for training/construction; two Ada GPUs for data-parallel evaluation
- evaluation: generation-based, greedy, repetition penalty 1.20, 32,768-token cap
- data: 685 verified, disjoint MATH-training traces; no gate/checkpoint response is used for training, calibration, or vocabulary ranking
- expected duration: roughly 40–100 hours on GPUs 2,3, depending on promotion
- checkpoint policy: retain only a same-suite improvement over B=0.787 or C=0.905; delete all other reproducible expanded checkpoints

## Question

Rounds 8–10 established strong post-training recipes in B and C, while Round 11
tests whether any sub-1.6-bpw representation has a live Bucket-A cold start.
Across the viable B/C models, most remaining error is still non-termination.
Round 12 asks a controlled question:

> Can one trace-learned brevity/reasoning prior survive compression, and does
> the answer change between short-chain and balanced-chain supervision?

The same learned source fans out into A, B, and C. This lets the round identify
whether a gain survives only BF16, C, B's calibrated GPTQ path, or an extreme A
representation instead of comparing unrelated training jobs.

## Phase 0 — evidence-adaptive Bucket-A selection

`scripts/25_select_round11.py` reads the deepest available tier for every true
Round-11 A representation. It selects up to three candidates while preserving
one scalar, one sparse-residual, and one vector-codebook branch when those
families have evidence. Depth of validation is ranked before accuracy.

Before Round 11 finishes, the deterministic fallback is
`ternary_protect_attn`, `sparse2_protect_attn`, and `vq15_protect_attn`. After
evidence arrives, no code change is required. `ROUND12_A_PRESETS=a,b,c` remains
an explicit override after analysis.

## Phase 1 — exact-Qwen ParoQuant control

Evaluate [`z-lab/Qwen3.5-4B-PARO`](https://huggingface.co/z-lab/Qwen3.5-4B-PARO)
at n=30 → 100 → 560. It is an official 4-bit Qwen3.5-4B reasoning checkpoint,
supported by pinned vLLM 0.19.1 through `paroquant==0.1.16`.

This is a method control, not yet a submission artifact: the public repository
is 3.82 GB because it includes an unquantized vision component. Its language
accuracy tells us whether pairwise rotations beat our RTN C recipe; a text-only
physical repack is justified only if the control wins. Failure is isolated and
cannot stop the core round.

## Phases 2–3 — two trace curricula

| branch | retained completion length | train length | LoRA | intended pressure |
|---|---:|---:|---:|---|
| `short2500` | ≤2,500 tokens | 4,096 | r16, α32 | strong termination prior |
| `balanced6000` | ≤6,000 tokens | 8,192 | r32, α64 | preserve more long-form reasoning |

Both run for one epoch at `5e-5`, batch 1, gradient accumulation 16, seed 6013.
Only completion tokens are supervised. LoRA is merged before compression, so
no candidate has an adapter-size or inference dependency. A BF16 n=30 control
checks whether the learned source itself remains healthy. The trainer now also
performs the final partial optimizer step instead of dropping traces when the
count is not divisible by the accumulation interval.

### C fan-out

Apply established group-128 `m5l6a8e4` RTN to each learned source. This exact C
allocation currently scores 0.905 at n=560, so the only changed variable is the
learned prior. Promotion thresholds are .75 at n=30 and .88 at n=100.

### B fan-out

Build `m16l16a8e8`, calibrate MLP and GDN to exact-code `m3l3a8e8` GPTQ-GAR on
128 verified traces, and physically pack 30,000 problem-first vocabulary rows.
The artifact must remain below 1,680,000,000 bytes and is restored with zero
fill for ordinary BF16 TA-path evaluation. Promotion thresholds are .55 at
n=30 and .74 at n=100. This is the full submission path, not a mask proxy.

### A fan-out

Apply the three selected Round-11 representations to each learned source. The
codes, scales, codebooks, positions, and 30k stored rows must account below
840,000,000 bytes. Expanded BF16 values exist only long enough to run the same
n=12 → 30 → 100 → 560 funnel used in Round 11.

This is a cheap first learned intervention, not QAT: the prior is merged and
then projected onto the compact representation. A failed branch should not be
confused with full GSQ/AQLM recovery training.

## Promotion and storage policy

| band | n=30 floor | n=100 floor for n=560 |
|---|---:|---:|
| A | .08 after the n=12 coherence screen | .20 |
| B | .55 | .74 |
| C | .75 | .88 |

At finalization:

- retain a B physical artifact only if it scores at least .790 over n=560;
- retain a C expanded checkpoint only if it exceeds .905 over n=560;
- retain no BF16 training source, B construction source, GPTQ diagnostic,
  restore, expanded A model, or losing artifact;
- preserve reports, summaries, generations, and logs as reproducible evidence.

Peak new disk should be approximately 25–40 GB. Interrupted jobs resume from
merged summaries and intact build products.

## Track-2 interpretation

Track 2 does not need a separate accuracy sweep. B's W3 and C's W5/W6/W8 body
formats now have a CUDA-realizability path through
[`Humming`](https://github.com/inclusionAI/humming)'s SM80+ W1–W8
BF16-activation kernels and
[vLLM's merged pack-quantized backend](https://github.com/vllm-project/vllm/pull/46389).
A compact
vocabulary needs a gathered embedding and retained-row output head; restoring a
dense zero-filled 248k head would not accelerate that component. End-to-end
kernel integration remains a short post-selection format/shape proof.

## Commands

Run only after Round 11 has printed its complete evidence block:

```bash
git pull
./scripts/setup_round12.sh
unset CUDA_VISIBLE_DEVICES
./scripts/run_round12.sh 2,3 data/traces.jsonl
```

Optional, resumable phase controls:

```bash
ROUND12_SKIP_PARO=1 ./scripts/run_round12.sh 2,3 data/traces.jsonl
ROUND12_SKIP_SHORT=1 ./scripts/run_round12.sh 2,3 data/traces.jsonl
ROUND12_SKIP_BALANCED=1 ./scripts/run_round12.sh 2,3 data/traces.jsonl
ROUND12_A_PRESETS=ternary_uniform,vq15_uniform ./scripts/run_round12.sh 2,3 data/traces.jsonl
```

Paste the final `ROUND 12 EVIDENCE` block unless its diagnostics report a real
failure.
