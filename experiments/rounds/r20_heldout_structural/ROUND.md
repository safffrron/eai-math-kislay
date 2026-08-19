# Round 20 — held-out distillation and structural correction allocation

Status: **COMPLETE** — 35/35 stages, six physical n=560 candidates, 11h29m
including one resumed evaluation after external GPU contention.

## Final result

Round 20 moves no frontier. The best row is the rank-8 top64/T2 uniform control
at `.886`, below Round 18 `.896` but statistically tied: it wins 23 paired
examples and loses 29 (p=.488). All six representations are safely below the B
ceiling, and the retention policy correctly deletes every new adapter.

| candidate | bytes | acc | parse | trunc | acc\|finished | p vs R18 |
|---|---:|---:|---:|---:|---:|---:|
| `b_r8_k64_uniform` | 1,657,230,599 | **.886** | .964 | .045 | **.927** | .488 |
| `b_r8_k64_tailboost` | 1,657,230,599 | .864 | .966 | .048 | .908 | **.0096** |
| `b_r8_k100_uniform` | 1,657,230,646 | .868 | .961 | .055 | .917 | **.0402** |
| `b_r8_k100_tailboost` | 1,657,230,650 | .873 | .954 | .054 | .923 | .0789 |
| `b_r16_mlp_tailboost` | 1,662,900,527 | .864 | .948 | .064 | .922 | **.0175** |
| `b_r16_attn_tailboost` | 1,651,501,216 | .880 | **.968** | **.039** | .916 | .2717 |

Held-out checkpointing is technically healthy but not an accuracy lever. Four
arms select step 24 instead of 25; the selected-versus-final validation gaps
are only `2.5e-6` to `3.8e-5`. The other two select the final step. This is much
smaller than generation variance and cannot explain the `.864–.886` spread.
Keep held-out selection as an overfitting alarm, but stop tuning checkpoint
timing as if it can recover leaderboard points.

The `.896→.886` comparison is not a clean estimate of the cost of holding data
out: Round 20 trains on 197 rather than 229 traces and uses seed 2001 rather
than the Round-18 seed. We therefore do **not** conclude that validation itself
hurts. The causal evidence is narrower: within every Round-20 training curve,
the chosen and final checkpoints have essentially indistinguishable held-out
loss, so checkpoint timing offers no measured leverage.

The teacher-fidelity hypothesis fails. Top100/T1 retains `.9988` probability
mass versus `.8962` for top64/T2, yet at rank 8 it changes uniform accuracy
`.886→.868` and tailboost `.864→.873`; neither paired contrast is significant.
More faithful cached probabilities do not imply a better correction. Since T=1
and T=2 objectives have different numerical scales, their raw losses are not
cross-cache comparable; the generation comparisons are decisive.

Tailboost is also not stable. At top64 it costs `.021` (27 uniform-only versus
15 tailboost-only, p=.088); at top100 it adds only `.005` (p=.784). Unlike the
Round-19 tail-only arm, it does not consistently reduce truncation. Fixed
answer-tail weighting is therefore closed rather than promoted to another
weight sweep.

The structural split gives one weak directional clue but no winner. MLP-only
rank 16 has the *lowest* held-out T=1 JSD (`.006260`) and still scores only
`.864`, a paired-significant regression against R18. Held-out teacher loss is
therefore invalid for comparing adapter target architectures. Attention/GDN-
only reaches `.880`, emits the fewest tokens (`7,097`), and has the lowest
truncation (`.039`). Its `+.007` contrast against the matched all-target arm is
not significant (p=.665), so component concentration is not adopted, but any
future adaptive-rank work should start on this side rather than the MLP.

The dataset split confirms a small quality regression rather than one noisy
contest. The best Round-20 row matches R18 on AIME (`.567`), loses two HMMT
questions (`.367` versus `.433`), and loses four MATH-500 questions (`.936`
versus `.944`). Attention/GDN-only repairs HMMT to `.467` and termination, but
its lower conditional correctness prevents a total-accuracy gain.

## Decisions after evidence

1. Retain Round 18 rank-8 top64/T2 final-step `.896` as the B frontier.
2. Use held-out teacher loss only as a safeguard; close it as a direct model-
   selection optimization and never compare its magnitude across temperatures.
3. Close top100/T1 cache fidelity and fixed 2× tail weighting as primary axes.
4. Close uniform higher rank and MLP-only concentration. Extra MLP correction
   capacity overfits both train and held-out teacher targets without helping
   math generation.
5. Preserve attention/GDN-only as a weak mechanism hint, not a candidate. A
   future structural method must change the representation or allocation rule,
   not run another nearby LoRA rank.
6. Move the next major round away from adapter hyperparameters toward frozen-
   grid quantization-aware updates, adaptive codebooks, or another genuinely
   different representation.

No diagnostics remain after the clean resume. The 258-minute final attention
evaluation reflects the external GPU-contention interruption, not model speed.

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
