# Round 20 — held-out distillation and structural correction allocation

Status: **READY TO RUN**. Six physical Bucket-B candidates form one causal
rank-8 factorial and one independent structural-capacity branch.

## Why this round

Round 19 closes two tempting local paths. C answer-tail Fisher does not
replicate, so Round 20 spends no compute on another sensitivity seed or final
byte. B grouped JSD does approximately replicate (`.896` then `.891`), but the
lowest training-loss checkpoint is worse than the final Round-18 checkpoint,
and uniform rank 14 significantly regresses despite a lower objective. The
next experiment must fix selection before changing the objective again.

The round therefore advances in both directions required by the project:

- **depth:** cross teacher-cache fidelity and tail emphasis at the known-good
  rank 8, selecting every arm on 32 deterministic held-out teacher traces;
- **breadth:** stop assigning equal rank to every Linear and concentrate a
  rank-16 correction separately in MLPs or attention/GDN projections.

## Six candidates

All arms start from the exact R13 physical W3/W4/W8 artifact, use grouped JSD,
train on the same deterministic 197/32 train/validation split, and charge every
adapter/config/base/keep-id byte against 1,682,400,000 bytes.

| candidate | rank | top-k / T | train positions | targets | question |
|---|---:|---|---|---|---|
| `b_r8_k64_uniform` | 8 | 64 / 2 | uniform | all | held-out-selected replication control |
| `b_r8_k64_tailboost` | 8 | 64 / 2 | all + 2× final 128 | all | can tail emphasis reduce truncation without tail-only damage? |
| `b_r8_k100_uniform` | 8 | 100 / 1 | uniform | all | cache fidelity at the correct rank |
| `b_r8_k100_tailboost` | 8 | 100 / 1 | all + 2× final 128 | all | interaction of cache fidelity and termination emphasis |
| `b_r16_mlp_tailboost` | 16 | 100 / 1 | all + 2× final 128 | MLP only | concentrate capacity where W3 causes most distortion |
| `b_r16_attn_tailboost` | 16 | 100 / 1 | all + 2× final 128 | full-attn + GDN | protect recurrent/attention reasoning instead |

`tailboost` never removes earlier reasoning tokens; it doubles the final 128
positions while retaining the uniform objective. Checkpoint selection always
uses **uniform** held-out loss, regardless of the training profile. Validation
runs every three optimizer steps and the selected state is copied before the
adapter is serialized.

The structural arms are not “rank 16 again.” Round 19 gave rank 14 to every
target and overfit. These arms use fewer target families and ask whether the
same byte class benefits from a nonuniform module allocation. MLP-only and
attention/GDN-only are mutually diagnostic: if both lose, equal-rank LoRA is
not merely allocating capacity badly; if one wins, a later adaptive-rank pass
has a causal starting point.

## Interpretation matrix

- top100 beats top64 at rank8: the sparse teacher cache was fidelity-limited;
- tailboost beats uniform at fixed cache: mild termination weighting transfers
  without the conditional-correctness loss of Round-19 tail-only training;
- neither factor helps: keep the simple Round-18 top64/T2 recipe;
- MLP-only wins: allocate recovery by quantization damage;
- attention/GDN-only wins: recurrent/attention fragility dominates body MSE;
- both structural arms lose: uniform rank8 is a useful regularizer, not merely
  an underallocated model.

Training and validation loss are mechanism diagnostics, never promotion
criteria. The only frontier criterion is physical n=560 accuracy with paired
flips against Round 18 `.896`.

## Funnel, evidence and retention

- n=30 floor `.70`, n=100 floor `.80`, then n=560;
- every package is physically rejected above the exact B ceiling;
- evidence reports train/held-out sizes, selected step, selected/final held-out
  loss, target profile, trainable parameters, bytes, per-dataset metrics,
  paired flips against Round 18, factorial contrasts, timings and diagnostics;
- only an arm above `.896` is retained; all other adapters/restores and both
  reproducible teacher caches are deleted after evidence is durable.

The round has 35 resumable stages. Progress is persistent and long-stage
heartbeats print every ten minutes.

## Run

```bash
git pull
./scripts/setup_round20.sh
./scripts/run_round20.sh 2,3 data/traces.jsonl
python scripts/60_collect_round20.py
```

Three GPUs (`2,3,4`) are supported for evaluation. Training/cache construction
uses the first listed GPU, while checkpoint evaluation is sharded across every
listed GPU. Expected runtime is roughly 9–16 hours on two RTX 6000 Ada GPUs;
held-out forwards make training deliberately slower than Round 19.
