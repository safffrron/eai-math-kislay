# Handoff — state of the project at checkpoint 4

A factual briefing for someone picking this up cold. Detailed evidence for
rounds 8–10 is frozen in [CHECKPOINT-4.md](CHECKPOINT-4.md); earlier checkpoints
remain historical snapshots.

---

## 1. Task and constraints

Compress `Qwen/Qwen3.5-4B` for a hidden math benchmark. Accuracy is ranked
independently inside three size bands, with no reward for being below a ceiling:

| Bucket | size ceiling | current state |
|---|--:|---|
| A | 0.84 GB | no viable candidate |
| B | 1.68 GB | 1.626 GB W3/W4/W8 artifact / **0.879 at n=560** |
| C | 3.36 GB | 3.349 GB short activation allocation / **0.923 at n=560** |

Retraining and custom compression/decompression are allowed. Working generation
cap is 32,768 tokens. The conservative denominator is 8.41 GB of text-only BF16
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

Track accuracy, parse rate, truncation, generated tokens, and accuracy when
finished. Gate noise is roughly ±5 points; n=560 or paired flips decide small
differences.

The BF16 reference is 0.940 at repetition penalty 1.20. rp=1.20 is also final
for physical Bucket B. Increasing to 1.25 can lower truncation while sharply
damaging completed answers.

---

## 3. Current candidates

### Bucket C

Round-13 short2500 plus activation-weighted allocation: 3,348,948,992 bytes,
**0.923 at n=560**, parse .961, truncation .041, and 7,817 mean generated
tokens. Its matched weight-MSE allocator scores .914. The older fixed
`m5l6a8e4` checkpoint at 2.86 GB/.916 remains the compact fallback.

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

## 6. Rounds 11–13 are complete; Round 14 is next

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

`PLAN.md` is the live strategy document. `experiments/rounds/<round>/ROUND.md`
holds per-round evidence. `experiments/records/*.json` is the durable result
ledger. Generated `RESULTS.md` and `EXPERIMENTS.md` are gitignored.

---

## 7. Operational state

Keep only `checkpoints/r08_gptq_m3l3a8e8` and the selected physical B artifact.
Expanded restores, diagnostic checkpoints, and losing artifacts are reproducible.
Audit with `python scripts/21_cleanup_checkpoints.py` before applying cleanup.

The verified one-environment stack is installed by `scripts/setup_round8.sh`.
Do not install the combined quantization extra: GPTQModel and vLLM have an
audited protobuf metadata conflict handled by that setup script.

Run final Round 14 on Pandu with:

```bash
git pull
./scripts/setup_round14.sh
unset CUDA_VISIBLE_DEVICES
./scripts/run_round14.sh 2,3 data/traces.jsonl
```

Round 13 moved C to .923 and B to .879; all five A rows failed at n=12. Round
14 has 12 arms: three block-adaptive C allocators, six physical B reinvestment
probes, and learned 2-bit/ternary/binary GSQ bodies for A. Expected duration is
roughly 80–220 hours. The runner is candidate- and layer-resumable and deletes
reproducible losers. Full protocol: `experiments/rounds/r14_refinement_gsq/ROUND.md`.
