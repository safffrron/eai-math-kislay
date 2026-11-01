# Round48 — canonical compressors and learned-source transfer

Status: **COMPLETE — REVIEWED2 NOVEMBER2026, 33 CONFIGURATIONS + THREE INCUMBENTS**

[Results and decisions](ANALYSIS.md), [raw failure review](FAILURE-REVIEW.md),
[compact exact evidence](reviewed-metrics.json). QTIP improves B main/GSM/fresh,
not contest; C has complementary contenders; every new A configuration fails.
Below preserves the original design. Next: [R49](../r49_precision_recovery/ROUND.md).

26 October 2026. [R47 review](../r47_outcome_learning/ANALYSIS.md) found no broad
advance: RL preserved more ability than canonical CE but lost to its parents.
The [coverage audit](../../../docs/research/PTQ-COVERAGE-AUDIT-2026-10-25.md)
also found that many prior “method tests” were only related proxies. R48 changes
the compression algorithm and starting weights before another adapter sweep.
No guaranteed frontier, novel-algorithm claim, submission or checkpoint.

## What is actually implemented

**Six A, fourteen B, thirteen C configurations.** Five numerical compressor
cores—HQQ, SINQ, GPTQ, GPTAQ and QTIP—plus two attributed author-trained models.
These are 33 configurations, not 33 independent algorithms. The original
[56-slot proposal](INITIAL-PROPOSAL.md) remains a research backlog; AWQ, Qronos,
YAQA, EXL3, faithful AQLM/PV/VPTQ and new full-parameter training are **not built**
in this runner. Failed local proxies did not exhaust those fields.

| Family / configurations | Count | Changed research premise |
|---|---:|---|
| `hqq_b,c`, `sinq_b,c`, `gptq_b,c`, `gptaq_b,c` |8|Actual numerical algorithms; common native tensor scope/source/embedding codec |
| `hqq_a_binary`, `hqq_a_mixed`, `sinq_a_mixed` |3|One-bit/ternary upstream low-rate representations rather than our old scalar recipe |
| `hqq_b_g64`, `sinq_b_g64` |2|Finer quantization groups; physical budget can reject |
| `hqq_c_w5e8`, `sinq_c_w5e8`, `hqq_c_w6e4`, `sinq_c_w6e4` |4|Spend C bytes on body precision versus embedding precision |
| `hqq_b_gdn4`, `sinq_b_gdn4` |2|MLP3, GDN/attention4, embedding3: protect recurrent/attention projections |
| `qtip_a_mlp1_gdn2`, `qtip_b`, `qtip_c`, `qtip_b_l12` |4|Real trellis + full-Hessian LDLQ; A MLP1/GDN2, B3, C4; L16 versus L12 depth test |
| `gptq_b_long`, `gptq_c_long`, `gptaq_b_long`, `gptaq_c_long` |4|128 longer contexts (up to16k) versus512 up to4k; actual token totals reported |
| `quasar_c`, `nota_c` |2|Published Qwen3.5-4B trained quantized weights; exact text-only code preservation |
| `hqq_b_quasar`, `sinq_b_quasar`, `hqq_a_quasar`, `qtip_a_quasar` |4|Recompress QUASAR's learned BF16 reconstruction to B/A; changed initialization |
| **Total new configurations** |**33**|Plus retained A R44 offline-JSD p2, B R43 tile, C R44 uniform6 |

Default B: body3/embedding4, group128. Default C: body4/embeddingBF16,
group128. Mixed scalar A: MLP ternary, GDN binary, attention2, embedding2,
group256. QTIP A: MLP1, GDN/attention2, embedding2. Every recipe keeps all
vocabulary rows and protects small GDN gates, norms and convolutions. Native
scope is 96 MLP +72 large GDN +32 full-attention projections =200.
Vision/MTP are outside this text-only experiment. GDN's elementwise recurrence
is not treated as an ordinary attention block or rotated across nonlinearities.

## Implementation and attribution

- [HQQ pinned source](https://github.com/dropbox/hqq/tree/d88a488ec8aa2d58362ef2038a52bca862db2e74)
  executes the upstream half-quadratic optimizer. Metadata follows its BF16
  inference casting; ternary codes are stored losslessly in base3.
- [SINQ pinned source](https://github.com/huawei-csl/SINQ/tree/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f)
  executes upstream1D Sinkhorn quantization. Its own kurtosis>5 RTN gate stays
  enabled and is counted in evidence. This is not a silent replacement by us.
- GPTQModel7.3.2 uses its native Qwen3.5 walker. GPTAQ selects the actual
  asymmetric-calibration option (alpha.25), **not** GPTQ_V2 file serialization.
  Installed version/config-source hash are saved; no package upgrades.
- [QTIP pinned source](https://github.com/Cornell-RelaxML/qtip/tree/e90c6688c8dfae326a3a81b5eb032db7c6680ec0):
  actual upstream Hadamards, full-Hessian block LDLQ, tail-biting Viterbi and
  3INST/V1 codebook. We discover native Qwen projections and capture full
  uncentered input second moments, then export the inverse basis into ordinary
  BF16 weights. No Llama forward or diagonal-only substitute. **No SU/SV or
  end-to-end fine-tuning**: this tests that explicit QTIP variant, not the best
  fully tuned paper result. L16 production, L12 B comparison; damping.01.
- [QUASAR author checkpoint](https://huggingface.co/QUASAR-QAT/Qwen3.5-4B-QUASAR-NVFP4/tree/e75e3cb55447ad2e3b6a47d50083bf60e605e3a3)
  and [Nota author checkpoint](https://huggingface.co/nota-ai/Qwen3.5-4B-QAD-W4A16/tree/a67b0fedb2b39cb057da6114e656b76b52d321b4)
  are pinned external trained models. We retain NVFP4/INT4 codes, scales and
  full embeddings, remove vision/MTP and decode for the same BF16 evaluation.
  QUASAR's activation-quantized inference is **not** reproduced by this BF16
  path; the test is its trained weight reconstruction. These are not our
  training, novel algorithms, or controlled same-training-data comparisons.
  Author training/pretraining overlap with benchmarks is not certified.

Lossless byte shuffle/zlib is shared. Embedding RTN128 is common to our newly
quantized recipes; no additional lossy quantizer is applied to their body
outputs. Author C models retain their original embedding representation.
All selected code/scale/inverse-basis data are charged in standalone containers.
Conservative actual package ceilings: **A864MB, B1,728MB, C3,456MB** (decimal).
Nominal bits alone never confer eligibility. Oversized outputs are retained as
build evidence but are not evaluated as eligible bucket candidates. A QUASAR
source may be decoded for recompression even if its C container is oversized;
the final A/B package must independently fit.

## Evaluation and selection

1. Freeze512 train-only traces, excluding exact-normalized dev/main/GSM/contest
   and R47 fresh questions. Share the calibration IDs among applicable methods.
   Long128 uses the first128 of that selection, with longer contexts; this is
   a context-distribution contrast, **not a matched-token causal comparison**.
2. Each eligible new model and three incumbents receives dev176, main560,
   GSM400 and contest63. A recipe stops early only if its first32 dev responses
   have zero parsed answers and at least29 truncations. Ordinary low accuracy
   does not trigger an unreported family-level rejection.
3. Before generation, reserve **fresh1024**:512 MATH TRAIN +512 GSM TRAIN,
   excluding normalized questions from **all existing data JSONL** and current
   panels/calibration. Pinned dataset revisions, exclusions and hashes are
   recorded. No near-duplicate/pretraining-clean claim. If512 unseen examples
   per source are unavailable, confirmation is explicitly blocked; the code
   does not silently reuse trained questions or shrink the panel.
4. After all initial results, freeze **top2 new eligible models per bucket**
   by mean(main accuracy, GSM accuracy), then contest, then smaller bytes as
   tie-breaks. Always include the three fixed incumbents. Only then evaluate
   nominees on fresh1024 and second contest seed4520. Fresh scores cannot change
   the frozen selection. A subset/debug run defers automatic confirmation.

Same BF16/full-vocabulary/thinking policy: T1,p.95,k20,pp1.5,rp1;
**32,000 output tokens per question**. Seed4510, second contest4520.
Do not equate local scores with TA leaderboard scores. Dev/main are exposed;
GSM400 has50related families; two contest seeds share63questions. R47 fresh256
is now exposed and excluded, not presented as new held-out evidence.

Maximum if everything fits and survives:36 initial workers ×1,199 responses
=43,164; up to9 final workers ×1,087 =9,783. **52,947 responses maximum**.
The actual number falls with size rejection/collapse; this is a multi-day
campaign, not a certified runtime estimate. The collector records paired
flips, parse/truncation, build errors/coverage/bytes and deterministic raw
failure samples. Inspect reasoning, not only the final accuracy column.

## Commands on Pandu

```bash
cd ~/projects/eai-math-kislay
conda activate eai
git pull
unset CUDA_VISIBLE_DEVICES
./scripts/setup_round48.sh
./scripts/run_round48.sh 2,3 data/traces.jsonl
```

Same command resumes; physical GPU list can change. `--plan` lists all recipes.
`--arms hqq_b,sinq_b,gptq_b,gptaq_b` is an explicitly partial run, not the full
campaign. Generation defaults to90% memory/max32 sequences; for a shared GPU:

```bash
./scripts/run_round48.sh 0 data/traces.jsonl --gpu-memory-utilization .65 --max-num-seqs 8
```

That caps generation, **not quantization/Hessian workspace**. Prefer empty
48GB GPUs for calibrated/QTIP builds. Each GPU runs an independent model,
not a two-GPU tensor-parallel model. Network is needed once for pinned sources,
author weights and uncached train datasets; restored model evaluation is local.
The verified CUDA stack is not modified. Setup installs `termcolor==2.4.0`
with `--no-deps` only if missing: this small Python logging dependency is
required by HQQ but was not part of the existing research environment.
An already working installation is kept; no wholesale upstream requirements.

Startup correction (26 October): GPTQModel7.3.2 **does support GPTAQ**. Its
metaclass hides the dataclass constructor behind `(*args, **kwargs)`, so the
old class-signature check falsely rejected it. Setup and build now share the
same real configuration constructor, verifying 3/4-bit GPTQ and GPTAQ without
changing the algorithms or CUDA stack. A successful setup/native-smoke receipt
is required before the runner starts data preparation or workers; a failed
setup cannot be followed by an unintended run. Changed code/runtime requires
setup again, not deletion of any completed experiments.

Historical question exclusions are streamed and hashed in a single pass with
visible progress and small per-file caches under `data/r48/.exclusion-cache/`.
An interrupted scan reuses completed files. Existing frozen manifests remain
valid; recreating an interrupted fresh-panel manifest cannot exclude its own
partially prepared output and change the reserved questions.

Completed HQQ/SINQ/QTIP tensor entries resume. GPTQ/GPTAQ resume from a completed
native checkpoint, not an interrupted calibration pass. QTIP shares a completed
full-Hessian cache per source across rates; an interrupted capture must repeat
that pass. Evaluation commits each64-question batch (initial dev32); only the
active batch can be lost. Errors print immediately; independent active workers
can finish but no new work starts after a failure. Heartbeats every30minutes,
plus candidate transitions and per-batch progress. A shared-source lock may
temporarily leave a worker waiting rather than duplicate capture/download.

Each worker evicts its own reproducible parts/native checkpoint after a valid
standalone container, and its BF16 restore after evaluation (override
`--keep-restores`). Packages, completed source Hessians, author source caches
and evidence stay. Plan roughly **150–200GB free workspace**, not a guarantee;
large packages/Hessians and two active BF16 copies dominate. GPTAQ host activation
storage may need tens to over100GB RAM **per worker**. Use one GPU if host RAM
is constrained; do not silently reduce calibration and call it the same arm.
No R47 or older files and no frozen submission repositories are changed.

```bash
python scripts/253_collect_round48.py
```

Send `runtime/final-evidence.txt`, `runtime/evidence.json` and
`runtime/failure-examples.json` under this round folder. Keep raw generations
on Pandu. The lookup/tree distinguishes built from measured, oversized from
failed, and proxy experiments from actual upstream algorithms.

## Local validation boundary

Pinned HQQ/SINQ parity for every configured bit-width/group-size pair,
QTIP1/2/3/4-bit circular-code
packing and native-dimension Hadamard parity; all-code NVFP4/INT4 decoder
fixtures; container roundtrip; interrupted evaluation resume; frozen nomination.
The tiny32-layer native-Qwen smoke checks200 projection exports, every decoded
HQQ/SINQ tensor, tied embeddings, and QTIP/NVFP4/INT4 through the offline
container/writer/native forward. CPU checks do **not** certify full4B CUDA
capacity, long GPTQ calibration, production-L16 QTIP runtime or vLLM generation.
Setup repeats small numerical/native tests in the existing Pandu environment.
The startup regression is also checked against the actual PyPI7.3.2 config,
adapter and logger source (not a mock config), including its metaclass and all
four real 3/4-bit GPTQ/GPTAQ constructors. Tests cover failed/stale setup,
streamed exclusions, interrupted preparation and deterministic fresh-panel
recreation. These tests do not run full-model GPU quantization locally.
