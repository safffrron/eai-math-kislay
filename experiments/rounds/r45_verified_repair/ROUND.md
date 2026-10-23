# Round45 — source, token identity and verified repair

Built21October2026; **reviewed23October2026**. [Results and decisions](ANALYSIS.md).
The design below is preserved as run, not an instruction to repeat it.
Focus B/C, retain the R44 A improvement.
No new checkpoint/submission. [R44 review](../r44_prefix_recovery/ANALYSIS.md).

## Changed premise

R44 improved teacher matching but not broad B/C accuracy. C is close to the
adapted BF16 source, while B shows quantity/word-preservation damage and
overthinking. Stop expanding unconditional same-prefix distillation sweeps.

| Arm/control | Question answered | Eligibility |
|---|---|---|
| short2500 BF16 vs pinned original Qwen3.5-4B | Did the old source adaptation limit current-policy reasoning? | BF16 diagnostic controls |
| retained short2500 uniform6 vs original uniform6 | Same basic codec, different source | C actual byte gate |
| B full source embedding + unchanged body | Is tied token input/output identity a bottleneck? | **Always ineligible diagnostic** |
| B1536 training-frequent missing token rows | Can a small charged repair exploit that bottleneck? | Build only if diagnostic gains>=3dev answers; actual B byte gate |
| B offline-JSD update ×.25 /×.5 | Can we keep transfer gains without truncation regression? | Two fixed depth probes; B byte gate |
| B verified CE /witness JSD | Correct solution learning vs repair of its own mistakes | Same parent/rank2/steps/anchors/problems; B byte gate |
| C verified CE /witness JSD | Capability improvement rather than better imitation alone | Same parent/rank16/steps/anchors/problems; C byte gate |

Eight new eligible candidate builds at most, plus one ineligible diagnostic;
retained C6 is an additional control/possible nominee. Four actual training
arms, not a large loss/seed grid. Conservative ceilings B1,728,000,000,
C3,456,000,000bytes; package every stored factor/row/runtime asset. A score
from the full-embedding diagnostic must never enter the eligible leaderboard.

## Data and treatment

- Freeze up to1024 (minimum512) complete <=8k source-answer-verified references
  from retained DeepMath training data. These are **reused source problems**,
  not newly collected or proof-certified reasoning.
- Two32k student rollouts/question/band; exact token IDs retained. Each failed
  question contributes at most one trajectory, preferring a finished error.
  Require128distinct failures or explicitly skip both training arms for that
  band. Mixed correct/incorrect student outcomes counted, not falsely required.
- CE arm learns the verified reference for those same failed questions.
  Witness-JSD teacher sees that reference in a system context and the student's
  current prefix. Student sees only the ordinary prompt and its own prefix.
  Teacher/student prediction sites are offset-aligned. **No CE on wrong tokens.**
- Every fourth step preserves a correct, finished student solution; reference
  fallback only if no such anchors exist. Both arms use the identical anchors.
-1024updates,3e-5→3e-6 LR,64logit positions. Repair alternates early <=4k
  and full <=16k prefixes with sites in the last2k; no missing-history window.
  Full witness can make teacher context longer. >16k student suffixes remain
  untrained and counted. This is not full32k training or outcome RL.
- Training snapshot every64updates, validation every256, loud nonfinite/OOM
  failures; no hidden shortening or silent fallback. Severe validation drift
  is a reported research rejection.

## Evaluation and selection

Frozen dev176 = old dev128 +48 reserved natural validation questions; the other
16 natural validation questions are used for training diagnostics. All are
historically exposed; no pristine holdout claim. Training IDs and normalized
question text must be disjoint from every evaluation panel.

Nominate at most one eligible challenger/band using dev alone, within2pp of
parent accuracy and4pp of parent truncation. Confirm parents, two BF16 source
controls and two nominees on main560/GSM400/contest63. Parents and nominees
get a second GSM/contest seed. No official label edits or selection on main.
Collector saves raw failures, paired wins/losses, source revision, learning
curves, bytes and actual per-shard runtime parameters. Related GSM families
and repeated seeds are correlated, not independent sample-size inflation.

TA-style local policy: full-vocab BF16, thinking, T1/p.95/k20/pp1.5/rp1,
32,000 output tokens **per question**. Existing vLLM0.19.1; not a new official
runtime certification. Changed concurrency on shared GPUs can alter stochastic
results and is recorded per shard.

## Run and resume

```bash
cd ~/projects/eai-math-kislay
conda activate eai
git pull
unset CUDA_VISIBLE_DEVICES
./scripts/setup_round45.sh
./scripts/run_round45.sh 2,3 data/traces.jsonl
```

Resume by rerunning the last command, including on a different GPU count:

```bash
./scripts/run_round45.sh 3 data/traces.jsonl
```

Shared-memory **generation** example:

```bash
./scripts/run_round45.sh 3 data/traces.jsonl --gpu-memory-utilization 0.65 --max-num-seqs 8
```

The fraction is of total GPU memory, not remaining free memory. These flags
do not cap PyTorch training; use a mostly free48GB GPU for the16k training
arms. CPU/native smoke is not a full-model CUDA capacity guarantee.

`--plan` lists66stages. Progress at stage boundaries; heartbeat30minutes,
training64steps. Each GPU runs an independent worker, not tensor parallelism.
Fixed logical evaluation shards survive physical GPU changes. Completed CPU
packing/data/source/mining stages are cached; only a needed evicted BF16
restore is recreated. Do not run concurrent R45 runners on the same checkout.

Original source download needs network once (or an already cached snapshot);
its HF revision is resolved once and frozen. Existing `eai` packages unchanged.
Allow80GB temporary free space plus any external HF cache. After completion,
only R45 BF16 restores and optimizer resumes are removed; compressed packages,
final factors, data and all evidence stay. Old rounds/releases are untouched.

Cost: up to4096 training rollouts and four1024-step training jobs, plus a
bounded confirmation funnel. Expect a long run, potentially multiple days on
two shared48GB GPUs; no calibrated wall-clock estimate yet. This is less full
evaluation breadth than R44, with more emphasis on corrective training.

Paste these files:

```bash
python scripts/233_collect_round45.py
```

`experiments/rounds/r45_verified_repair/runtime/{final-evidence.txt,evidence.json,failure-examples.json}`.

## Research basis, not novelty claims

[Self-Supervised On-Policy Distillation](https://arxiv.org/abs/2605.17497)
motivates conditioning a teacher on successful reasoning while correcting a
failed student prefix. [Reward-Gated OPD](https://arxiv.org/abs/2607.04037)
motivates not trusting every teacher continuation. This suite uses source-answer
verification, not their full RL/group estimators or a faithful replication.
R33/R37 sparse repair pilots and R41 CE already exist: the changed premise is
substantial distinct failed-question coverage, privileged witness conditioning,
correct-student preservation, extended full-prefix coverage and physical export.
