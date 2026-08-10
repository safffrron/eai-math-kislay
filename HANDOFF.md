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
| B | 1.68 GB | physical 1.680 GB / 0.787 at n=560 |
| C | 3.36 GB | 2.86 GB / 0.950 gate, 0.905 at n=560 |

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

`m5l6a8e4`, rp=1.20: 2.86 GB, 0.950 gate, 0.905 checkpoint. It beats the larger
`m5l6a8e8` on the AIME/HMMT hard tail and has 0.5 GB more size margin. This is
the C submission.

### Bucket B

Both candidates preserve exact GPTQ codes/scales and selected original-id
embedding rows in a compressed artifact, then restore an ordinary HF checkpoint:

| candidate | rows | artifact bytes | margin | gate | n=560 |
|---|--:|--:|--:|--:|--:|
| B0/B1 | 30k | 1,664,388,274–1,664,393,290 | ~18 MB | 0.780–0.800 | 0.786 |
| B2 | 36k | 1,680,036,274 | 2.364 MB | **0.810** | **0.787** |

B2 is the byte-maximized frontier; B0/B1 is the size-safe fallback. Their n=560
difference is one problem and must not be called an accuracy gain.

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

These may be revisited only if a materially different mechanism changes the
premise—for example progressive training plus neuron alignment is not the same
experiment as raw sharing.

---

## 6. Round 11 is complete; Round 12 is the next operation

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

Round 12 is finalized from this evidence. It selects three A bases with usable
adapter margin, trains short- and balanced-chain LoRA priors, merges them, and evaluates each learned
source through physical B, established C, and selected A paths. On the balanced
branch, rank-8/rank-16 MLP LoRA residuals are then trained on the compressed A
restores, stored unmerged, and charged by actual bytes below 840 MB. The official
Qwen3.5 ParoQuant INT4 checkpoint is an isolated control. Full protocol:
`experiments/rounds/r12_learned_cross_band/ROUND.md`.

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

Run Round 12 on Pandu with:

```bash
git pull
./scripts/setup_round12.sh
unset CUDA_VISIBLE_DEVICES
./scripts/run_round12.sh 2,3 data/traces.jsonl
```

Only reproducible intermediates and losing checkpoints are deleted. Expected
duration on two RTX 6000 Ada GPUs is roughly 75–180 hours depending on
promotion. A qualifying A result retains its adapter and exact expanded base
until a physical compact packer is built. Paste the final `ROUND 12 EVIDENCE`
block; individual logs are needed
only if its diagnostics section reports a real failure.

Round 13 is already staged but should wait until Round 12 releases the GPUs. It
does not depend on a Round-12 winner: two rate–distortion C allocations, two
physical asymmetric-vocabulary B artifacts, and three activation-aware/SRR A
representations form seven arms. It adds no packages to the verified
environment. After Round 12 completes:

```bash
git pull
./scripts/setup_round13.sh
unset CUDA_VISIBLE_DEVICES
./scripts/run_round13.sh 2,3 data/traces.jsonl
```

The full protocol is
`experiments/rounds/r13_discrete_allocation/ROUND.md`; paste its final
`ROUND 13 EVIDENCE` block.
