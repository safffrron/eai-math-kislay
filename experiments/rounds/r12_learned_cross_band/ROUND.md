# Round `r12_learned_cross_band`

## Final evidence — completed 2026-08-11

Round 12 completed successfully. The pasted collector block is frozen in
`archived-summary.json`; raw GPU-side summaries and generations remain the
fine-grained evidence.

### Decision table

| branch | deepest tier | accuracy | parse | truncation | mean tokens | decision |
|---|---:|---:|---:|---:|---:|---|
| Paro INT4 control | n=560 | .886 | .907 | .104 | 10,151 | healthy, but below established C |
| Hadamard `m5l6a8e4` | n=560 | .887 | .911 | .098 | 9,999 | reject transform coding |
| short2500 `m5l6a8e4` | n=560 | **.916** | .950 | .052 | 7,805 | **new C frontier** |
| short2500 gauge C | n=560 | .909 | .938 | .070 | 8,323 | reject gauge on the winning source |
| balanced6000 C | n=560 | .914 | .946 | .061 | 7,509 | healthy, below short2500 |
| balanced6000 gauge C | n=560 | .914 | .963 | .041 | 7,284 | gauge changes failure mix, not accuracy |
| short2500 B, zero fill | n=560 | .814 | .907 | .111 | 9,374 | improves old .787 B frontier |
| short2500 B, token fill | n=560 | **.834** | .929 | .082 | 8,501 | **new B frontier** |
| balanced6000 B, zero/token | n=100 | .680/.660 | .810/.780 | .070/.100 | 9,702/9,946 | reject curriculum for B |

The short token predictor occupies 701,760 bytes, reconstructs held-out rows at
cosine 1.000000 and relative RMSE 0.000557, and improves the same physical
short-B weights by two accuracy points over zero fill. It is therefore a real
predictive-coding gain, not a vocabulary-mask comparison.

Actual zlib coding of the B integer streams saves 101,175,782–101,185,142
bytes. The zero-order bound leaves 114,244,432–114,252,384 bytes of headroom.
This exceeds the 16 MB promotion threshold by more than sixfold, so Round 13
implements physical lossless artifact coding and spends the recovered capacity
on body/vocabulary alternatives.

### Bucket-A conclusion

All 13 A rows stopped at n=12 with zero accuracy. Every row also had zero parse:
short/balanced cold projections, all three balanced post-projection recoveries,
and both short/balanced Hadamard controls. Recovery did not merely fail to
improve the cold start; each recovered row truncated all 12 generations.

This closes ordinary MLP-only LoRA recovery from the compressed reconstruction,
the tested learned priors, and fixed Hadamard transforms for Bucket A. It does
not close mechanisms that change the compact representation itself. Round 13
therefore keeps only five cheap, genuinely different A screens:
activation-weighted ternary on original/short sources, activation-ordered
sigma-delta ternary, and rank-4/rank-8 structured residuals.

### Round-level conclusions

1. A learned brevity prior survives both B and C compression and chiefly cuts
   non-termination; short2500 is the correct source, not balanced6000.
2. Bucket C moves from .905 to .916 and Bucket B from .787 to .834 at n=560.
3. Token-dependent omitted-row reconstruction is useful; constant fills remain
   closed.
4. Paro, Hadamard, and SwiGLU gauge balancing do not beat the ordinary short C
   path.
5. Lossless entropy coding has enough measured capacity to be an implemented
   representation, not just a future audit.

- initial design: 2026-08-10, before Round-11 evidence
- scope: all three size buckets, with learned recovery plus cross-domain source-coding controls
- hardware: one RTX 6000 Ada for training/construction; two Ada GPUs for data-parallel evaluation
- evaluation: generation-based, greedy, repetition penalty 1.20, 32,768-token cap
- data: 685 verified, disjoint MATH-training traces; no gate/checkpoint response is used for training, calibration, or vocabulary ranking
- expected duration: roughly 75–180 hours on GPUs 2,3, depending on promotion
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

## Phase 0 — Round-11-driven Bucket-A recovery selection

Round 11 closed every training-free cold start at n=12. The final deterministic
portfolio therefore selects representations by **adapter headroom and distinct
failure behavior**, not by meaningless ties at zero accuracy:

| base | Round-11 behavior | base bytes | charged recovery |
|---|---|---:|---:|
| `ternary_mlp_binary_gdn` | 100% truncation; scalar-family control | 813,326,272 | rank-8 MLP LoRA |
| `vq15_uniform` | finished 11/12; zero parse | 755,808,192 | rank-16 MLP LoRA |
| `vq1_mlp_protect_gdn` | finished 7/12; zero parse | 752,426,944 | rank-16 MLP LoRA |

`scripts/25_select_round11.py` returns this recovery portfolio even on a fresh
clone whose raw Round-11 summaries are absent. `ROUND12_A_PRESETS=a,b,c` remains
an explicit operator override.

## Phase 1 — exact-Qwen ParoQuant control

Evaluate [`z-lab/Qwen3.5-4B-PARO`](https://huggingface.co/z-lab/Qwen3.5-4B-PARO)
at n=30 → 100 → 560. It is an official 4-bit Qwen3.5-4B reasoning checkpoint,
supported by pinned vLLM 0.19.1 through `paroquant==0.1.16`.

This is a method control, not yet a submission artifact: the public repository
is 3.82 GB because it includes an unquantized vision component. Its language
accuracy tells us whether pairwise rotations beat our RTN C recipe; a text-only
physical repack is justified only if the control wins. Failure is isolated and
cannot stop the core round.

## Cross-domain additions

These were selected by parallel searches across computer science, electrical
engineering/signal processing/control, and physics/applied mathematics. An
analogy enters the runner only when it has an explicit representation, exact
byte accounting, an ordinary BF16 reconstruction path, and a cheap failure
gate.

| transplant | domain | band | stored cost | decisive comparison |
|---|---|---|---:|---|
| token-string ridge prediction | predictive/graph coding | B | ~0.702 MB | same artifact restored with zero vs predicted omitted rows |
| positive up/down gauge balancing | symmetry/gauge fixing | C | 0 bytes | ordinary vs gauge-fixed `m5l6a8e4` per learned source |
| Walsh-Hadamard coefficient coding | audio/image transform coding | A/C | 0 transform bytes | matched scalar-code budget, killed at n=12 or n=30 |
| integer-stream entropy audit | lossless source coding | B | report only | actual zlib round-trip plus zero-order lower bound |

### Predictive omitted-row reconstruction

The tokenizer already contains a deterministic string for every token. For
each token, derive 272 features (normalized UTF-8 byte counts, log-length,
first-byte and last-byte classes), fit a ridge dictionary on source embedding
rows, and store that dictionary at INT8 group-256. Its expected payload is
701,760 bytes, well inside the 30k artifact's margin. At restoration it predicts
all rows and then scatters the exact stored 30k rows over them. The output head
still suppresses omitted IDs, so this changes input reconstruction without
opening an invalid output vocabulary. This directly tests the signal left by
Round 9's invalid base-fill control; unlike the rejected mean fill, it is
token-dependent and submission-valid.

### Exact SwiGLU gauge preconditioning

For `down(silu(gate(x)) * up(x))`, multiply each `up` row by positive `c` and
the corresponding `down` column by `1/c`. The function is unchanged; choose
`c=sqrt(rms(down-column)/rms(up-row))` before group quantization. The runner
verifies sampled BF16 outputs and aborts above 1% relative L2, stores no scale,
then compares gauge-fixed and ordinary C compression on identical learned
weights. This is the neural analogue of cross-layer equalization, but limited
to an exact Qwen symmetry rather than an approximate rewrite.

### Fixed transform codec

Apply an orthonormal Walsh-Hadamard transform independently to each power-of-two
weight group, quantize the coefficients with the matched scalar budget, and
invert before normal evaluation. The transform is regenerated from group width
and has no payload. Generic unaligned DCT/wavelet coding is low-priority because
dense weights are often noise-like; therefore the C control starts at n=30 and
the two A controls start at n=12. They progress only if generation survives.

### Entropy headroom

For every integer buffer in each physical B artifact, `scripts/29_entropy_audit.py`
computes zero-order entropy and an actual zlib stream, verifies byte-exact
decompression, and records SHA-256. It does not claim hypothetical savings as
model size and does not alter the evaluated artifact. An rANS physical repack
and rate-distortion reinvestment are earned only if exact savings exceed 16 MB.

The underlying precedents are
[transform quantization](https://arxiv.org/abs/2009.01174),
[cross-layer equalization](https://arxiv.org/abs/2008.05767),
[graph signal recovery](https://arxiv.org/abs/1503.05432), and
[asymmetric numeral systems](https://arxiv.org/abs/1311.2540).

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
Each branch also receives the exact MLP gauge preconditioner above, making the
ordinary/gauge pair a controlled quantization comparison rather than another
training run.

### B fan-out

Build `m16l16a8e8`, calibrate MLP and GDN to exact-code `m3l3a8e8` GPTQ-GAR on
128 verified traces, and physically pack 30,000 problem-first vocabulary rows.
The artifact must remain below 1,682,400,000 bytes. The same physical artifact
is restored once with zero fill and once with its stored token-string predictor;
both follow the ordinary BF16 TA path. Promotion thresholds are .55 at n=30 and
.74 at n=100. This is the full submission path, not a mask proxy. Its integer
streams also receive the exact lossless entropy audit.

### A fan-out

Apply the three selected Round-11 representations to each learned source. The
codes, scales, codebooks, positions, and 30k stored rows must account below
840,000,000 bytes. Expanded BF16 values exist only long enough to run the same
n=12 → 30 → 100 → 560 funnel used in Round 11.

Unlike the original Round-11 implementation, every omitted embedding/head row
is physically zeroed before evaluation and generation is restricted with the
exact saved `keep_ids.json`. Merely masking 30k output IDs while leaving all
248,320 input rows available would undercharge the representation and is not
accepted as physical Bucket-A evidence.

This is a cheap first learned intervention, not QAT: the prior is merged and
then projected onto the compact representation. A failed branch should not be
confused with full GSQ/AQLM recovery training.

Round 11 showed that this cold projection is not enough. Every selected base is
therefore evaluated as a physically zero-filled n=12 cold control. On the
`balanced6000` branch, the runner then trains an MLP-only LoRA **from the
compressed reconstruction itself**. The unmerged BF16 LoRA factors are the
stored correction stream; their actual adapter-directory bytes are added to the
base representation and asserted below 840,000,000 bytes. The factors are
merged only into the temporary BF16 evaluation checkpoint. This is a genuine
post-projection recovery representation: unlike ordinary pre-quantization SFT,
the optimizer sees the low-bit damage it must correct.

Recovery also uses the base's exact `keep_ids.json`: omitted completion IDs are
masked from supervision and omitted logits are excluded from the softmax
denominator. This keeps training consistent with the same compact-vocabulary
semantics used by the physical evaluation path.

If a recovery reaches n=560 at accuracy at least 0.20, cleanup retains its
unmerged adapter **and the exact expanded base reconstruction it was trained
against**. The final collector keeps only the best such pair. The expanded base
does not count toward the compact byte claim; it is retained temporarily so a
later physical packer can encode the exact winning reconstruction without
retraining or relying on approximate reproducibility.

The short branch remains a cold control by default to avoid duplicating three
expensive recovery jobs. `ROUND12_RECOVER_SHORT=1` enables the same adapters on
it; `ROUND12_SKIP_A_RECOVERY=1` disables recovery entirely. Any adapter that
does not reach the n=560 tier is deleted after its report and generations are
saved.

Two additional fixed-transform representations—Hadamard ternary and Hadamard
binary-plus-sparse-residual—are matched to the corresponding scalar storage
budgets. They are deliberately kill-gated rather than promoted from weight MSE.

## Researched but not blindly scheduled

- **Rate-distortion water-filling and log-scale DPCM:** strongest next physical
  packer if the entropy/scale audit finds at least 16 MB. Per-group bit choices
  must be solved against actual bytes and activation-weighted distortion; a
  coarse component-level guess would duplicate earlier sweeps.
- **Permutation-aligned depth prediction:** exact MLP neuron permutations can
  align gate/up rows and down columns before inter-layer residual coding. It
  reopens Round 10's failed deltas only if a local matching probe cuts residual
  error by at least 25%; unaligned deltas stay closed. Precedents are
  [Git Re-Basin](https://arxiv.org/abs/2209.04836) and
  [optimal-transport model fusion](https://proceedings.neurips.cc/paper/2020/hash/fb2697869f56484404c8ceee2985b01d-Abstract.html).
- **Tensor-train vocabulary reconstruction:** ranks 64/128 could encode a full
  tied table in roughly 2.7/10.6 MB, but TT-SVD and output-head semantics need a
  separate screen. The sub-megabyte predictor is the cheaper Round-12 test.
- **Sigma-delta/error-feedback ternary:** byte-identical to scalar ternary, but
  credible only after activation-derived coordinate ordering is captured.
- **GDN balanced truncation:** potentially frees tens of millions of weights,
  but recurrence stability requires state observability and long-drift tests;
  it is not mixed into an already large round without that diagnostic.
- **Tensor-network/MERA/MPO replacement and full tensor hypercontraction:** too
  much architectural surgery for a pre-evidence Round 12; keep for a later
  training round if scalar/vector A remains coherent but below target.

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
ROUND12_SKIP_TRANSFORM=1 ./scripts/run_round12.sh 2,3 data/traces.jsonl
ROUND12_SKIP_SHORT=1 ./scripts/run_round12.sh 2,3 data/traces.jsonl
ROUND12_SKIP_BALANCED=1 ./scripts/run_round12.sh 2,3 data/traces.jsonl
ROUND12_SKIP_A_RECOVERY=1 ./scripts/run_round12.sh 2,3 data/traces.jsonl
ROUND12_RECOVER_SHORT=1 ./scripts/run_round12.sh 2,3 data/traces.jsonl
ROUND12_A_PRESETS=ternary_uniform,vq15_uniform ./scripts/run_round12.sh 2,3 data/traces.jsonl
```

Paste the final `ROUND 12 EVIDENCE` block unless its diagnostics report a real
failure.
