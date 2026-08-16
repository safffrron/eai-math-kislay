# Handoff — checkpoint 5, Week-1 submission, and Round 15

A factual briefing for someone picking this up cold. Detailed evidence for
rounds 11–14 and the week-1 submission decision is frozen in
[CHECKPOINT-5.md](CHECKPOINT-5.md); rounds 8–10 are frozen in
[CHECKPOINT-4.md](CHECKPOINT-4.md), and earlier checkpoints remain historical
snapshots.

The live week-1 artifact, evaluation, link, hash, and submission receipt record
is [WEEKLY-CHECKPOINT-1.md](WEEKLY-CHECKPOINT-1.md).

---

## 1. Task and constraints

Compress `Qwen/Qwen3.5-4B` for a hidden math benchmark. Accuracy is ranked
independently inside three size bands, with no reward for being below a ceiling:

| Bucket | size ceiling | current state |
|---|--:|---|
| A | 0.84 GB | no viable candidate |
| B | 1.68 GB | 1.626 GB W3/W4/W8 artifact / **0.879 at n=560** |
| C | 3.36 GB | 3.350 GB block-64 allocation / **0.930 expanded; 0.914 physical at n=560** |

The final TA clarification allowed any or all targets, with one Track 1 and one
Track 2 model of the same target per form response. Week 1 submitted physical
B/20% and C/40% artifacts to both tracks. Lower targets have an undisclosed
point advantage; official evaluation will determine how it trades against
accuracy. A is paused because every candidate remains at zero accuracy.

Retraining and custom compression/decompression are allowed. Research runs use
a 32,768-token cap; the submitted evaluator defaults to 65,536 while remaining
configurable. The conservative denominator is 8.41 GB of text-only BF16
parameters; whether the course measures that or the full 9.31 GB repository is
still unresolved.

Hardware is `pandu` with 4 × RTX 6000 Ada 48 GB, normally using physical GPUs
2 and 3 for data-parallel evaluation. A100-80GB is reserved for work that truly
needs it. Code is edited locally, pushed to GitHub, then pulled on the server.

---

## 2. Model and evaluation facts

The text model has 4,205,751,296 parameters: 53.9% MLP, 24.0% Gated DeltaNet,
15.1% tied embedding/head, and 7.0% full attention. There are 32 decoder layers:
24 GDN and 8 full-attention layers. The tied vocabulary has 248,320 rows.

Evaluation is generation-based, greedy plus a configured repetition penalty:

| tier | contents | n |
|---|---|--:|
| gate | hard MATH-500 | 100 |
| checkpoint | MATH-500 + AIME25 + HMMT Feb25 | 560 |
| holdout | AIME26 + HMMT Feb26 | 63 |

The Week-1 C candidate is frozen as R14 `short_c_block64_activation`; the B
candidate is R13 `short_b_m3l4a8e8_body_token_zlib`. The repository contains a real flat-payload
block-adaptive packer/decompressor, a resumable weekly runner, a paired evidence
collector, and a generator for the prescribed private CS6013 submission tree.
The full weekly runner finished on Pandu, including physical size, restoration,
n=560 evaluation, and the selected C holdout.

The first physical run measured 3,350,387,629 on-disk bytes and 3,349,966,080
tensor bytes, SHA256 `662c5d2d170b18e23297b27fc0099831f1dcce1c836109d0e5d45dd85ff37d09`.
The restored model scored .980 gate and .914 checkpoint. It stopped before
holdout because historical Round-14 raw generations had been cleaned, not due
to a model/evaluation failure. The resumed runner accepts the authoritative
physical n=560 result and proceeds to the sealed holdout.

The resumed run completed the sealed holdout at .540 (34/63): AIME26=.667 and
HMMT Feb26=.424, with .317 truncation and .791 accuracy among finished rows.
All four prescribed GitHub folders and public Hugging Face repositories are
live, and the user confirmed both 20% and 40% form responses were submitted on
August 14. Official acceptance/accuracy is pending. Exact URLs, artifact hashes,
and the clean-room C40 restore record are in `WEEKLY-CHECKPOINT-1.md`.

Track accuracy, parse rate, truncation, generated tokens, and accuracy when
finished. Gate noise is roughly ±5 points; n=560 or paired flips decide small
differences.

The BF16 reference is 0.940 at repetition penalty 1.20. rp=1.20 is also final
for physical Bucket B. Increasing to 1.25 can lower truncation while sharply
damaging completed answers.

---

## 3. Current candidates

### Bucket C

Round 15 independently repeated the short2500 row-block-64 allocator. Seeds
1501 and 1502 score **.930/.927 at n=560**, bracketing Round 14's .929 and
confirming that the mechanism is not a one-sample accident. Equal-mean
consensus scored .920, block32 and block128 .918, and boundary blend .912.
More calibration moments and finer/coarser allocation were not better under
the tested estimator.

The distinction between expanded and physical evaluation is now critical.
Seed 1501 is the best expanded candidate at 3,349,982,464 charged bytes, but
the last fully packed/restored C artifact scored .914. Do not promote .930 as a
new submission artifact until the exact selected codes/scales are packed,
restored without requantization drift, and evaluated at n=560.

### Bucket B

Round 13 supersedes the B0/B2/Round-12 plateau. Short2500 plus GPTQ W3 MLP/W4
GDN/W8 full attention, 30k rows, the 701,760-byte token predictor and physical
zlib coding scores **.879 at n=560** in 1,626,481,790 bytes. It parses .970 and
truncates only .037. Historical rows:

| candidate | rows | artifact bytes | margin | gate | n=560 |
|---|--:|--:|--:|--:|--:|
| B0/B1 | 30k | 1,664,388,274–1,664,393,290 | ~18 MB | 0.780–0.800 | 0.786 |
| B2 | 36k | 1,680,036,274 | 2.364 MB | **0.810** | **0.787** |

B2 and B0/B1 are historical fallbacks. Exact zlib audit of the Round-12 B stream
saves about 101.18 MB, which Round 13 now physically reinvests.

Round 15's four hard-target recovery profiles all lost: uniform/tail .841,
boundary .838, and early .832. Tail produced the best conditional accuracy
(.955) but worst truncation (.120); boundary produced the best truncation
(.093) but conditional accuracy fell to .921. None is retained. These runs do
not cleanly prove adaptation caused the regression: every arm also re-GPTQ
calibrated with seed 1505, while the .879 frontier used the default seed, and
there was no unchanged seed-1505 control.

### Bucket A

No candidate. A zero-accuracy object is not a frontier merely because it fits.

---

## 4. Results that constrain future work

1. Exact `m3l3a8e8` scores **0.000 RTN → 0.860 GPTQ**. Quantizer choice, not
   nominal bits, caused the original 3-bit cliff.
2. Physical B scores 0.786–0.787 at n=560 with `acc|finished` 0.957–0.971.
   Its remaining loss is again mostly termination.
3. 30k → 36k rows costs 15.648 MB, covers ten more of 660 prompts completely,
   and changes n=560 accuracy by only 0.001. More rows are not a primary lever.
4. rp above 1.20 is harmful. At B2, rp=1.25 changes truncation 0.18 → 0.14 but
   `acc|finished` 0.988 → 0.860.
5. Hard MLP sharing scores zero at BF16 for factors 2 and 4.
6. Shared anchors plus rank-16/32/64 follower deltas also score zero. Even
   factor 2/rank 64 finishes 43% and answers none correctly; factor 8 truncates
   every problem at every tested rank.
7. The 685 verified shortest-correct traces contain about 3.41M tokens and are
   available for calibration and a first adapter pilot.
8. Short2500 improves both viable bands: B .787→.834 and C .905→.916 at n=560.
9. Round-12 zlib savings are ~101.18 MB; predictive token fill beats zero by .020.
10. All Round-12 A learned-prior, recovery, and Hadamard rows remain zero/zero-parse.
11. Round-13 activation allocation beats weight allocation only on short2500:
    .923 vs .914; on original Qwen it loses .902 vs .907.
12. Physical zlib savings rise to 164.46 MB for W3/W4/W8, funding B=.879.
13. Activation-weighted ternary, sigma-delta and rank-4/rank-8 residual A all
    fail the n=12 coherence gate; training-free A representation search is closed.
14. Round-14 block-64 allocation raises C .923→.929; block16/block4 regress,
    so sensitivity estimates become noisy or fragmented at very fine granularity.
15. More B input rows and W9 attention do not beat .879; W10/W11 and 100k-W3
    exceed the physical ceiling. Capacity-only B refinement is closed.
16. Learned GSQ four-level weights regain partial coherence (parse .583), but
    remain 0/12 and 195 MB outside A; in-band ternary/binary remain zero-parse.

---

## 5. Closed paths

- RTN below 4 bits as evidence about architectural viability.
- Group size 64.
- Repetition penalties above ~1.20.
- Constant omitted-row reconstruction.
- More vocabulary rows as the main B improvement.
- Any training-free hard MLP sharing.
- Any training-free anchor-plus-low-rank MLP sharing, including larger rank.
- Structural depth pruning for long-CoT math.
- Balanced6000 as the learned source for B/C.
- Fixed Hadamard coefficient coding.
- Exact SwiGLU gauge balancing as an accuracy improvement.
- Ordinary MLP-only LoRA recovery from the compact A reconstruction.

These may be revisited only if a materially different mechanism changes the
premise—for example progressive training plus neuron alignment is not the same
experiment as raw sharing.

---

## 6. Rounds 11–14 are complete; global distillation is next

Round 11 deliberately paused B optimization and ran an extensive A funnel:

1. calibrated MLP-only and full-body 2-bit GPTQ controls;
2. three sub-840 MB ternary/component-allocation models;
3. two binary-plus-exact-sparse-residual models;
4. five 1.0–1.5-bit residual vector-codebook models;
5. automatic n=12 → 30 → 100 → 560 promotion based on generation accuracy,
   parse, truncation, and accuracy when finished.

Outcome: all 12 candidates stopped at n=12. Both GPTQ controls scored 0/12 and
all ten nominal A representations scored 0/12 with zero parseable answers.
`vq15_uniform` nevertheless finished 11/12 and `vq1_mlp_protect_gdn` finished
7/12, proving the failure is damaged reasoning rather than termination. The
original A checkpoints retained uncharged input rows, but that only made these
negative screens more generous. Training-free A is closed.

The round also fetched one pinned official GSQ revision and smoke-tested its dense
Qwen3.5 wrapper and binary/ternary primitives in the current environment. It
does not install GSQ or replace Torch/vLLM. The audit passed at commit
`03fc16484c36`; full learned-grid integration remains available after the
cheaper charged recovery test.

The full design, storage arithmetic, thresholds, and research sources are in
`experiments/rounds/r11_extensive_a/ROUND.md`.

Round 12 then found a real cross-band learning gain. The short2500 source raises
`m5l6a8e4` C from .905 to .916 and physical token-filled B from .787 to .834 on
n=560. The 701,760-byte token predictor adds two points over zero fill on the
same B weights. Balanced6000, Paro, Hadamard and gauge controls do not beat the
winning paths. Every A row—including post-projection LoRA recovery—remains zero
accuracy and zero parse at n=12. Zlib audit savings are about 101.18 MB.
Full evidence: `experiments/rounds/r12_learned_cross_band/ROUND.md`.

Round 13 then raised C to .923 with short-source activation allocation and B to
.879 with a physical W3/W4/W8 entropy-coded artifact. Round 14 refined C to
.929 at row block 64, and Round 15 independently reproduced it at .930/.927.
Round 15 rejected raw sensitivity consensus, boundary blending, and every
hard-target B recovery artifact. Its B regression is calibration-seed
confounded, so the next work is controlled attribution rather than a larger
training dose. The durable mechanism-by-mechanism audit is
`TECHNIQUE-RETROSPECTIVE.md`.

If A is revisited, its next premise is global reasoning-aware quantization. First recover
nonzero correctness in the out-of-band four-level GSQ control using token- or
sequence-level BF16-teacher distillation on verified math traces. Only after it
passes n=12 should the least-sensitive blocks be annealed to binary. The
measured representation endpoints permit roughly 56% four-level blocks under
840 MB before exact scale/metadata accounting. If the control still scores
zero, stop scalar-grid work and move to an architecture-changing learned
codebook or progressively trained alignment mechanism.

Week-1 submission work is closed. Do not modify the submitted folders except
for a genuinely necessary evaluator fix, and record any such correction.
Round 15 is complete. Its detailed evidence, promotion decisions, and causal
limitation are in
`experiments/rounds/r15_reasoning_aware/ROUND.md`.

`PLAN.md` is the live strategy document. `experiments/rounds/<round>/ROUND.md`
holds per-round evidence. `experiments/records/*.json` is the durable result
ledger. Generated `RESULTS.md` and `EXPERIMENTS.md` are gitignored.

---

## 7. Operational state

Keep both compressed Week-1 artifacts, the selected C/B source checkpoints,
the Round-15 seed1501 allocation/sensitivity state, and the short2500 source.
Expanded restores, diagnostics, and losing artifacts are reproducible.
Audit with `python scripts/41_cleanup_checkpoints.py --post-submission` before
applying that script's exact allow-list.

From Round 15 onward, logs live under each round's `logs/` directory and new
checkpoints use `checkpoints/rNN/` subdirectories. The historical flat logs can
be moved without deletion using `scripts/46_workspace_hygiene.py`; exact rules
and legacy exceptions are in `NAMING-CONVENTIONS.md`.

The verified one-environment stack is installed by `scripts/setup_round8.sh`.
Do not install the combined quantization extra: GPTQModel and vLLM have an
audited protobuf metadata conflict handled by that setup script.

Round 14 can be reproduced on Pandu with:

```bash
git pull
./scripts/setup_round14.sh
unset CUDA_VISIBLE_DEVICES
./scripts/run_round14.sh 2,3 data/traces.jsonl
```

The runner is candidate- and layer-resumable and deletes reproducible losers.
Full evidence and protocol:
`experiments/rounds/r14_refinement_gsq/ROUND.md`.

Round 15 can be reproduced with:

```bash
git pull
./scripts/setup_round15.sh
unset CUDA_VISIBLE_DEVICES
./scripts/run_round15.sh 2,3 data/traces.jsonl
```

Its two sensitivity replicates use the first two GPUs concurrently;
construction/training uses the first GPU and evaluation uses every supplied
GPU. Regenerate paste-ready evidence with `python scripts/48_collect_round15.py`.

Next, physicalize the exact C seed-1501 representation and run the three-arm B
causal matrix: unchanged re-GPTQ at seed 0, unchanged re-GPTQ at seed 1505, and
uniform adaptation re-GPTQ at seed 0. Also score the merged BF16 adapted model
before quantization and record code-change fractions/layerwise divergence.
Only after those controls should a large soft-logit fake-quant QAT round be
built.

Round 16 now implements that work in
`experiments/rounds/r16_physical_causal/ROUND.md`. It adds a raw physical C
control and a same-byte block-floating FP16-scale candidate, unchanged B GPTQ
seed-0/seed-1505 controls, and pre/post-GPTQ adaptation measurements. Run:

```bash
git pull
./scripts/setup_round16.sh
unset CUDA_VISIBLE_DEVICES
./scripts/run_round16.sh 2,3 data/traces.jsonl
```

The terminal prints a progress heartbeat every 60 seconds. A second terminal
can query `.work/r16/progress.json` with `scripts/49_round_progress.py show`.
