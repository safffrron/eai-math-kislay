# Round 18 — checkpoint refinement

Status: **READY TO RUN**. This is the long Week-2 checkpoint round. It is
designed to resolve two different open questions rather than optimize one local
choice eight times.

## Premises

The physical Bucket-C frontier is Round 16's raw-scale block64 artifact:
3,350,409,198 disk bytes and .932 checkpoint accuracy. Round 17 showed that a
fresh global reallocation can regress even when it receives another 9 MB.
Round 18 therefore freezes every Round-16 block width and permits only upward
width transitions. The extra stream is a successive-refinement layer.

The Bucket-B frontier is the retained Round-13 `m3l4a8e8` physical artifact:
1,626,481,790 bytes and .879 checkpoint accuracy. Hard-target training before a
new GPTQ pass lost its benefit. Round 18 instead trains a small LoRA correction
directly on the restored quantized source, stores that correction as part of
the compressed representation, and never requantizes it.

Bucket A is intentionally gated. Every global 1–2-bit cold start through Round
14 scored zero. The new distillation objective must first demonstrate recovery
on the viable B source; a later round can then transfer the winning objective
to learned 2-bit training without conflating two unproven mechanisms.

## Research basis

This is not a generic LoRA sweep. `LLM-QAT` established data-free teacher
generation as a low-bit training signal (https://arxiv.org/abs/2305.17888),
`Reasoning-QAT` found knowledge distillation substantially more robust than
plain language-model loss for low-bit reasoning models
(https://arxiv.org/abs/2601.14888), and `UPQ` uses generalized
Jensen–Shannon distillation during progressive precision reduction
(https://arxiv.org/abs/2506.09104). Round 18 transfers those objective choices
to a different, tightly controlled premise: a small residual learned *after*
the exact physical GPTQ artifact, so its correction is not erased by a later
projection. The top-64 teacher cache follows the practical retained-logit
pattern documented for Qwen3.5 GKD in ms-swift
(https://github.com/modelscope/ms-swift/blob/main/docs/source_en/BestPractices/Qwen3_5-Best-Practice.md).

For the later A branch, LC-QAT's learned discrete affine mapping is the more
relevant end-to-end mechanism than another local layer reconstruction pass
(https://arxiv.org/abs/2606.10531). It is recorded here as the transfer target,
not silently bundled into this round.

## Portfolio

### C: monotonic enhancement of the `.932` artifact

All four arms start from the exact Round-16 allocation, use row blocks of 64,
and target 3,359,000,000 tensor bytes (below the 3.36 GB physical ceiling after
headers). A hard invariant rejects any downgrade.

| Candidate | Ranking signal for the added bytes | Role |
|---|---|---|
| `c_nested_act` | sequence activation second moments | strongest historical signal |
| `c_nested_weight` | plain reconstruction error | non-task-aware control |
| `c_nested_fisher` | full completion diagonal Fisher | Round-17 secondary signal |
| `c_nested_tail` | last 128 answer tokens' Fisher | answer/termination-specific signal |

The evidence records old→new width transitions, upgraded blocks and weights,
added bytes, predicted distortion reduction, component allocation, and pairwise
upgrade-set overlap. This will tell us *where* each method spent its capacity,
not only whether its final sample was correct.

### B: physically stored recovery after quantization

One teacher cache is computed from the short-correct BF16 source over the exact
30k retained vocabulary. At each supervised position it stores the top 64
probabilities plus a single probability mass for all other retained ids. Four
rank-8 full-projection adapters then share the same initialization, records,
optimizer, and two-epoch schedule:

| Candidate | Objective |
|---|---|
| `b_postq_hard_r8` | restricted-vocabulary hard CE |
| `b_postq_kl_r8` | temperature-2 forward KL |
| `b_postq_mixed_r8` | 50% hard CE + 50% KL |
| `b_postq_jsd_r8` | grouped Jensen–Shannon distillation |

The representation validator charges the canonical `.ptz`, keep-id file, all
adapter weights/configuration, and the training manifest against the exact
1,682,400,000-byte B ceiling. Evaluation reconstructs a fresh model from those
files before every arm; a training-time merged checkpoint is never trusted.

## Promotion and checkpoint rules

- C: n=30 accuracy at least .85, then n=100 at least .91, then n=560.
- B: n=30 accuracy at least .70, then n=100 at least .82, then n=560.
- A new frontier requires n=560 and a valid physical representation.
- A C arm must exceed `.932`; a B arm must exceed `.879`.
- Paired flips, parse/truncation behavior, per-dataset metrics, and exact bytes
  are considered alongside raw accuracy before the checkpoint decision.

## Evidence contract

`scripts/57_collect_round18.py` prints both outcome and mechanism evidence:

1. final funnel metrics and physical margins;
2. C allocation transitions, distortion reduction, and upgrade-set overlap;
3. teacher-cache coverage and retained probability mass;
4. every adapter's first/final/best losses, gradient norms, trainable and disk
   bytes, and reconstruction path;
5. paired flips against the R16 C and R13 B generations;
6. per-dataset accuracy/truncation for every n=560 arm;
7. actual per-stage timings and diagnostic log matches.

The terminal heartbeat is deliberately only once every ten minutes. Persistent
weighted progress remains available in `.work/r18/progress.json`.

## Run

```bash
git pull
./scripts/setup_round18.sh
./scripts/run_round18.sh 2,3 data/traces.jsonl
python scripts/57_collect_round18.py
```

Three GPUs are allowed (`2,3,4`), but they only increase evaluation parallelism;
capture, packing, and adapter training use the first listed GPU.
