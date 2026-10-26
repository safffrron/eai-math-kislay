# Round47 — correctness learning on frozen compressed models

Built24October2026; **REVIEWED26October — no broad frontier gain**.
[Analysis](ANALYSIS.md), [failure review](FAILURE-REVIEW.md), and
[reviewed evidence](reviewed-evidence.json). B RL500/560 versus parent508;
C RL508 versus525. CE falls442/465. All12 physical exports pass; do not
promote any final treatment. Original design follows for provenance.

91resumable stages, four training arms,
three refresh waves,12physical exports. No upload, checkpoint celebration or
guaranteed hidden-leaderboard score is implied.

## Hypothesis and contrast

R44–46 mostly transferred teacher probabilities or solutions. R46's repairs
often reduced length without fixing mathematical errors; its source labels
also included invalid gold answers and nonunique constructions. We have not
established that those methods exhaust learning on a compressed model.

| Arm | Starting model | Learning signal | Charged residual |
|---|---|---|---|
| `b_ce` | R43 B tile-weight | Canonical worked solutions | rank2 |
| `b_rl` | Same B parent | Four sampled attempts, correctness advantages + .1solution CE | rank2 |
| `c_ce` | R44 short2500 uniform6 | Canonical worked solutions | rank16 |
| `c_rl` | Same C parent | Four sampled attempts, correctness advantages + .1solution CE | rank16 |

C uniform6 is the recent main/contest leader, not a proven universally better
model. Also retain/recheck C R18 and C witness-JSD, B tile and B matched CE.
A is deliberately unchanged: this round concentrates compute on B/C gains.

## Data, objective and compute

1. Download only official **TRAIN** splits of
   [MATH](https://huggingface.co/datasets/EleutherAI/hendrycks_math) and
   [GSM8K](https://huggingface.co/datasets/openai/gsm8k), pin their resolved
   revisions, cache and hash the selected data. Keep exact rational/integer
   answers, omit proof/construction/image questions and overlong references.
   Exclude exact-normalized overlap with existing evaluation panels. This
   is not a claim of pretraining-disjointness or proof-certified source labels.
2. Reserve128MATH+128GSM questions as a **fresh final-only panel**. Separately
   freeze three768question pools (384of each source); pools do not overlap.
3. Per band/wave, sample four attempts/question from the current physical RL
   package:18,432attempts maximum across the round. Use unfiltered softmax
   T1,p1,k−1,pp0,rp1 so the behavior log-probability matches the trained policy.
   Training max15,360new tokens in16,384context; this is explicitly shorter
   than evaluation. Completely generated groups only: no treating a truncated
   chain as a wrong answer. Report incomplete/all-correct/all-wrong groups.
4. Select at most256mixed-outcome questions/wave, balanced by source where
   available, with deterministic question hashing rather than shortest-answer
   selection. At least16required; insufficient yield stops explicitly. All
   yields are logged, and small yield is not a failed test of the whole method.
5. Both objectives see identical selected questions. One optimizer update per
   question, up to768updates/arm across three waves. CE trains the canonical
   solution. RL uses leave-one-out reward advantages over four attempts,
   PPO-style ratio clipping .2, sampled log-ratio-square trust penalty .02
   against the original compressed parent, plus .1canonical-solution CE.
   AdamW1e−5→1e−6 cosine per wave, gradient clip1; optimizer continues across
   waves. LR, rank and question exposure match; **FLOPs do not** (RL processes
   four trajectories). This is clipped token-mean RLOO, not exact sequence-sum
   REINFORCE or a faithful implementation of DAPO/GRPO.
6. Uniformly sample up to256completion prediction sites per trajectory across
   its **full** context. Canonical sites refresh per visit; RL sites/logprobs
   are fixed per sampled trajectory, and new trajectories replace them each
   wave. No tail weighting, train-only final answer in inference context,
   verbosity reward or external teacher. Correctness is exact numeric equality
   of a single final boxed answer, not proof verification.
7. Export BF16-rounded factors on the unchanged compressed base. Each wave is
   a standalone physically measured package. Later waves sample the previous
   RL export, not the original model or FP32 training master. One residual
   per tensor; no accumulating extra adapters/bytes across waves. Caches use
   unchanged encoded base streams to avoid repeated entropy fitting.

The policy objective is differentiated through the whole16kprefix with
gradient checkpointing/CPU saved-tensor offload. Sampled logits bound memory;
all four trajectories are accumulated before one RL optimizer update.
Original-parent logprob caches are only small arrays, not whole hidden states.
No extra reference model needs to reside on the GPU. First-step sampler/HF
logprob drift, clip fractions, trust penalty, CE, gradient norms, scored-token
exposure and actual physical changes are included in the evidence.

## Evaluation and decision

Every wave gets fixed dev176; these scores do **not** change the schedule or
select training steps. All four final-wave models receive main560, GSM400,
contest63 twice and fresh256. Five retained controls receive the same panels;
matching R46 results are reused by package/data/runtime/seed identity, otherwise
regenerated. Fresh256 is new for all nine models. Evaluation remains unchanged:
full-vocab BF16, thinking, T1,p.95,k20,pp1.5,rp1,32,000new tokens/question.
Training policy is intentionally unfiltered; it is not claimed to match every
evaluation sampling transform.

Report paired fixes/breaks, both contest seeds and question-cluster intervals,
plus complete failures and sampled excerpts. Fresh heldout accuracy, actual
deployment size and broad paired gains matter; lower CE/shorter answers do not
promote a model. GSMfamilies and repeated contest questions are correlated.
No retrospective relabeling of historical scores. A course score of10 may be
normalized and is not proof of100%accuracy on these local panels.

## Commands

```bash
cd ~/projects/eai-math-kislay
conda activate eai
git pull
unset CUDA_VISIBLE_DEVICES
./scripts/setup_round47.sh
./scripts/run_round47.sh 2,3 data/traces.jsonl
```

Resume with the same run command; completed stages and eight-question rollout
batches are reused, training resumes within8updates. GPU IDs/count can change.
GPU generation settings are configurable:

```bash
./scripts/run_round47.sh 3 data/traces.jsonl --gpu-memory-utilization 0.65 --max-num-seqs 8
```

The percentage applies to vLLM generation, **not training**. Training still
needs a mostly free48GB GPU. With a busy GPU, do not assume .65limits training.
Default generation .92/max_num_seqs32; CPUs only do data, decode and packaging.
Each worker restores its model then starts GPU work immediately; complete
restores persist through interruptions. No dummy GPU reservations or changes
to other users' processes. At end only R47 decoded copies/duplicate resume
states are deleted; compressed packages/factors/final states/evidence stay.

Budget: first fetch requires internet for the two public datasets, no new
models/dependencies. Allow110GB temporary free disk. Expect roughly **1–3days
on two48GB Ada GPUs**, a planning range rather than a measured ETA: there are
up to18,432training responses plus confirmation and multiple long-context
backwards. Training/context length and mixed-group yield dominate uncertainty.
Stage counts are task counts, not equal-duration percentages.

```bash
python scripts/245_run_round47.py 2,3 --plan
python scripts/246_collect_round47.py
```

Send `runtime/evidence.json`, `runtime/failure-examples.json` and
`runtime/final-evidence.txt`. Logs show stage start/completion,30minute active
heartbeat, rollout progress every64questions and training every16groups.

## Research basis and boundary

- [Back to Basics / RLOO](https://arxiv.org/abs/2402.14740): simple outcome
  policy gradients without adding a learned value network. We adapt the idea
  to a frozen compressed base with a charged BF16 residual.
- [DAPO](https://arxiv.org/abs/2503.14476): motivates mixed-outcome data and
  explicit truncation handling. This implementation differs in objective,
  data, resource budget and reference regularizer; not a DAPO reproduction.
- [Reasoning-QAT](https://arxiv.org/abs/2601.14888): motivates investigating
  correctness training after a coherent low-bit warm start, not claiming
  equivalent results on Qwen3.5 or the same hardware.

The changed premise is real outcome gradients on cleaner, refreshed data,
not a new quantization algorithm. Unit tests and tiny native Qwen backward /
two-wave exports are local verification only. Full4B CUDA capacity and actual
vLLM sampling still require Pandu; no claim that those have run locally.

Local verification:82targeted R45–47/container tests and17workspace,
lookup/submission regression tests passed. Native tiny Qwen exercised both
residual ranks, real policy gradients, two-wave optimizer continuation, exact
decoder equality and repeated completed-stage reuse. Dataset tests enforce
TRAIN-only requests, disjoint pools/holdout, revision freezing and resume.
No CUDA model weights were available locally; the4B run remains unmeasured.
