# Round49 — precision reinvestment and fixed-code recovery

Status: **COMPLETE — reviewed5 November2026.** 16 new configurations: A4/B6/C6,
plus seven retained controls. [Analysis and failure review](ANALYSIS.md): useful
B out4 challenger, complementary C leaders, all new A0/32. Four screen stops
and one identity selection were explicit. No release changes. Below is the
original predeclared design, not instructions to rerun it.

## Why this round

[R48](../r48_canonical_frontier/ANALYSIS.md) finally changed the B frontier:
QTIP B scores516/560 main,370/400 GSM and989/1024 reserved fresh, versus
507/343/949 for the submitted tile model. Contest does **not** improve across
both seeds. QTIP's remaining wrong answers disproportionately exhaust32k.
C has complementary winners, not one dominant model. Cold A still collapses.

We therefore spend actual unused checkpoint bytes and recover the successful
representation itself. This is not another LoRA sweep on the old B parent.
R48 QTIP used the upstream rounding core without fine-tuning; fixed-code
diagonal recovery is a bounded, new-to-this-project test of that missing
optimization step. It is **not** full QTIP SU/SV/rotation tuning, nor a claim
that channel gains or mixed precision are novel algorithms.

Research basis: [QTIP paper](https://arxiv.org/abs/2406.11235),
[upstream implementation and tuning](https://github.com/Cornell-RelaxML/qtip),
and the actual installed [GPTQModel7.3.2 configuration](https://github.com/ModelCloud/GPTQModel/blob/v7.3.2/gptqmodel/quantization/config.py).
YAQA improved rounding, AQLM/PV, AWQ, VPTQ and full-parameter training remain
open; this round does not pretend to exhaust them. We prioritize the measured
QTIP gain over adding another large collection of unrelated proxies.

## All16 new configurations

| Bucket | Candidate | Intervention |
|---|---|---|
| B | `b_qtip_out4` | Replace24 GDN output projections with exact QTIP4 codes |
| B | `b_qtip_attn4` | Replace32 full-attention projections with QTIP4 |
| B | `b_qtip_out_attn4` | Both interventions; test their interaction |
| B | `b_qtip_down4` | Replace32 MLP down projections with QTIP4 |
| B | `b_qtip_gain_kd` | Learn input/output channel gains on QTIP B; KL+.1CE |
| B | `b_qtip_gain_ce` | Same parent/data/capacity; CE-only control |
| C | `c_qtip_mlp6` | QTIP C body with HQQ6 MLP matrices |
| C | `c_qtip_gdn6` | QTIP C body with HQQ6 large GDN matrices |
| C | `c_hqq6_embed8` | HQQ6 body, full-vocabulary RTN8 embedding instead of4 |
| C | `c_gptaq_gdn8_e8` | New native GPTAQ: GDN8, other body4, embedding8 |
| C | `c_gptaq_mlp8_e8` | New native GPTAQ: MLP8, other body4, embedding8 |
| C | `c_qtip_gain_kd` | Frozen QTIP C codes plus learned channel gains |
| A | `a_qtip_down2_out3` | QTIP A: MLP down1→2 and GDN output2→3 |
| A | `a_qtip_gate2_out3` | QTIP A: MLP gate1→2 and GDN output2→3 |
| A | `a_down_gain_kd` | Recover first A upgrade even if its cold screen fails |
| A | `a_gate_gain_kd` | Recover second A upgrade even if its cold screen fails |

The four B precision treatments are ablations, not four independent algorithms.
Splices use real retained entries from the **same** short2500 source. They do
not interpolate models trained from unrelated initializations. A's32 upgraded
MLPs reuse R48 full input Hessians, upstream L16 QTIP quantization and original
per-tensor seeds. Small GDN dynamics/gates, norms and convolutions stay protected.

Seven controls: R44 A offline-JSD p2, R43 B tile, C uniform6, R48 QTIP B,
QTIP C, HQQ6 C and GPTAQ C. Matching R48 panel evidence is referenced only
when model identity, data, policy and runtime agree. It is not relabeled as
new generation. Default memory.9 matches most completed R48 confirmations.

## Recovery objective and exact export

All200 large native projections get one input and one output log-gain vector.
Frozen weight codes are unchanged. The forward materializes
`BF16(exp(log_out) * W * exp(log_in))` using the same FP32 multiplication
order as offline reconstruction, rather than assuming an activation-side
factorization has identical BF16 arithmetic. Gains are clamped to±.2 in log
space, with1e-3 squared-gain regularization. These are small charged side data,
not an uncharged reference model. The restored result is ordinary dense BF16.

Training:1,024 complete canonical TRAIN solutions (512 MATH/512 GSM), up to
6,144tokens,256updates×4 accumulation,128 sampled completion positions per
example, learning rate2e-4→2e-5. Teacher is retained short2500 BF16, not pristine
Qwen. KL uses the full vocabulary at those positions; prompt tokens are not
CE targets. Validation128 has32 fixed balanced selection examples; validate
step0/64/128/192/256 and select minimum KL+.1CE, including identity step0.
An identity-selected export is recorded and not re-evaluated as a new model.
Nonfinite updates fail visibly; no silently skipped gradients.

State saves every16updates, so interrupted learning loses at most15 updates.
Gradient checkpointing is used; no full4B/48GB CUDA capacity certification is
possible on the local CPU machine. Do not change the verified eai environment.

## Measurement and stop rules

- Standalone physical ceilings: A864,000,000B; B1,728,000,000B;
  C3,456,000,000B. All sizes are measured, not inferred from nominal bits.
  Oversized models are explicitly rejected before generation.
- Each new model gets dev32. Require≥2 correct and≥16 parsed. Failure stops
  its expensive panels; a physically fitting A parent may still receive its
  scheduled recovery treatment. This avoids R48's zero-accuracy confirmations.
- Survivors: main560, GSM400, contest63 at seeds4510 and4520. Main/dev are
  exposed; GSM400 has50 related families, not400 independent task families.
- Same BF16/thinking, T1, top-p.95, top-k20, presence1.5, repetition1.0,
  **32,000 new tokens per question**. This is local vLLM0.19.1 research, not
  official eval.sh certification or proof of an unknown hidden-test score.
- Rank with equal weight main, GSM and mean of two contest accuracies. Freeze
  top1 new A/top2 B/top2 C among survivors, then run these plus all7 controls
  on new reserved fresh1024. Never fill an A slot with a collapsed zero model.
- Fresh512 MATH+512 GSM and validation64+64 exclude every recorded question
  by normalized exact hash. Training excludes recorded evaluation panels but
  can reuse earlier TRAIN examples. All come from pinned public TRAIN splits;
  no pretraining-unseen or near-duplicate-clean claim. Insufficient eligible
  questions stop data preparation explicitly rather than weakening exclusions.

## Run and resume

```bash
cd ~/projects/eai-math-kislay
conda activate eai
git pull
unset CUDA_VISIBLE_DEVICES
./scripts/setup_round49.sh
./scripts/run_round49.sh 2,3 data/traces.jsonl
```

Optional shared-GPU generation budget:

```bash
./scripts/run_round49.sh 2,3 data/traces.jsonl --gpu-memory-utilization 0.75 --max-num-seqs 16
```

This fraction controls vLLM, **not** training/GPTAQ/QTIP allocation. Use mostly
free48GB GPUs for build/training. Each GPU owns one independent candidate;
three IDs also work. Ctrl-C stops this runner's children; rerun the same command
with available GPU IDs. Completed packages, learning snapshots and64-response
batches resume. A failed worker is printed immediately; other active workers
may finish, but new workers do not start until the next invocation.

Setup runs local native smoke and actual GPTAQ configuration checks, with no
package upgrades. Source dataset downloads may be needed once. R48 exclusion
caches are reused; completed R49 data preparation does not rescan historical
generations. Restore remains CPU/disk work with four lossless-decode threads,
cached per active model. It does not reserve an idle GPU from other lab users.

Progress reports candidate-stage completion and a30-minute active heartbeat;
individual logs include saved batches and learning updates. `--plan` lists
recipes; `--arms name1,name2 --no-confirm` is a partial diagnostic, not a full
round. No made-up precision in runtime ETA: plan **multi-day** execution on
two GPUs, depending heavily on32k truncation and the surviving A candidates.
Keep roughly100–150GB free headroom for new packages and transient native/
BF16/gradient work; storage and elapsed time are estimates, not measured R49.

```bash
python scripts/262_collect_round49.py
```

Return `evidence.json`, `failure-examples.json`, `final-evidence.txt` from
`experiments/rounds/r49_precision_recovery/runtime/`. Evidence includes actual
sizes, learning/validation curves, selected step, changed BF16 elements, source
and GSM-family breakdown, paired flips, wrong-finished versus wrong-truncated,
and compact trace excerpts pointing to full server generations.

## Retention and validation

Keep the R48 parent packages named in setup and `checkpoints/r48/hessians/short2500`, all R49 packages,
small learning state, data and evidence. R49 deletes only its own regenerable
native/parts/BF16 copies after successful export/evaluation. It never changes
R48 artifacts, Week08 releases or the CS6013 submission repo.
For old R48 author caches and opt-in rejected weights, preview
`python scripts/264_cleanup_after48.py --drop-rejected --while-round49` with the
[documented retention policy](../../../docs/operations/POST-MIDTERM-RETENTION.md).
Add `--apply` after preview. R49 and its vLLM descendants can continue; old
conflicting workers still block. R49's named parents and cache remain untouched.

CPU unit/integration checks cover selectors, actual GPTQModel7.3.2 mixed-bit
configuration, data separation, gain gradients, exact fused-BF16 decoding,
control reuse, positive screens, nominations, standalone splices and resume.
The native32-layer Qwen smoke checks all200 linears, checkpointed CE/KL
backward, unchanged identity logits, exact loaded tensors, tied embeddings and
exact post-update offline-reloaded logits. This is not a CUDA capacity test.
