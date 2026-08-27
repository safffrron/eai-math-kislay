# Round 32 — reliability-aware on-policy distillation

Status: **COMPLETE — 91/91 stages in 11h13m; no frontier movement**

Round 31 produced the first matched improvement after the measurement reset:
identity-teacher on-policy reverse-KL gained 24/1120 answers over same-run R13
and won both checkpoint replicates. It did not beat R13 on the 65k hard-tail
diagnostic. Round 32 spends the earned depth right on independent replication,
data scaling, and supervision reliability. It does not reopen concise prompts,
JSD, nearby learning rates, quantizer thresholds, or compression-local proxies.

## Research basis

[Rethinking OPD](https://arxiv.org/abs/2604.13016) finds that successful
on-policy distillation needs compatible teacher/student thinking patterns and
new teacher capability on student-visited states. That agrees with Round 31:
the identity teacher works while concise conditioning fails.

The new question is where identity-teacher feedback is trustworthy.
[IW-OPD](https://arxiv.org/abs/2606.22600) assigns extra weight before a prefix
has accumulated large teacher/student discrepancy and reports gains up to 6.9
points on AIME25. [PW-OPSD](https://arxiv.org/abs/2605.21606) reaches a
different conclusion in privileged reasoning self-distillation: later
positions are the strongest predictor of viable teacher alternatives. Round 32
tests both directions against the same uniform full-data control rather than
choosing one from paper-level results.

[FiRe-OPD](https://arxiv.org/abs/2606.02684) filters low-confidence
trajectories, then softly emphasizes positions where the teacher is confident
and the student is uncertain. The project port retains the exact local-support
reverse-KL implementation from Round 31, drops the bottom 25% of trajectories
by mean teacher log-probability, and applies entropy-derived soft weights.

[Relay-OPD](https://arxiv.org/abs/2607.26057) identifies prefix failure as a
central OPD problem and shows that limited teacher correction can beat merely
truncating bad paths. [ReOrder-OPD](https://arxiv.org/abs/2608.10905) likewise
finds that teacher continuation reliability predicts training value. Round 32
does **not** claim to reproduce either system: its bounded bridge replaces a
failed student trajectory with the teacher trajectory only when the latter is
verifier-correct. This tests whether trajectory-level rescue deserves a later
token-level relay implementation.

## Causal matrix

Every trainable result is the same 1,626,481,790-byte R13 artifact plus one
charged rank-8 adapter. All arms use the unmodified BF16 `short2500` identity
teacher and the exact deployed 30k vocabulary.

| candidate | changed premise |
|---|---|
| `rep_identity_384` | Exact Round-31 recipe on a new all-trace rollout and training seed; mandatory through n=560 regardless of small-tier rank. |
| `scale_identity_685` | Does expanding 384 trajectories to all 685 usable problems reproduce or strengthen the gain? |
| `iw_identity_685` | IW-OPD-style early-prefix weighting from cumulative unsigned teacher/student discrepancy. |
| `late_identity_685` | PW-OPSD-style increasing position weight, matched in maximum multiplier to IW. |
| `fire_identity_685` | FiRe-style bottom-quartile trajectory filtering plus teacher-confidence/student-confusion soft weights. |
| `rescue_identity_685` | Outcome-routed whole-trajectory teacher rescue for failed student rollouts; a bridge, not Relay-OPD. |
| `refresh_identity_685` | A genuine second identity-teacher policy iteration initialized from the Round-31 winner. |

Two controls run at every promoted tier: reconstructed R13 and the frozen
Round-31 identity adapter. This separates a reproducible method gain from
ordinary invocation drift.

## Data and objective contract

- A new seed freezes all 685 verified training problems; no evaluation prompt
  enters training.
- R13, frozen Round-31 identity, and BF16 teacher each produce one independent
  temperature-one 8,192-token rollout per problem.
- The teacher cache retains exact label log-probability, 30k-vocabulary
  entropy, top-256 support, and the explicit other-mass bin at up to 1,024
  positions per response.
- `rep_identity_384` deterministically selects 384 records and 32 validation
  rows. Full-data arms use 64 validation rows.
- Reliability weights change gradient allocation only; all candidates keep the
  same rank, target modules, optimizer family, one-epoch budget, and physical
  accounting.
- The teacher-rescue arm uses a teacher trace only when the R13 trace is wrong
  and the teacher trace is verifier-correct. Its rescue count and unresolved
  count are frozen before training.

## Generation and statistical contract

- All seven arms receive n=30 physical screens.
- Generation selects the top four for repeated n=100; exact replication is forced forward
  even if it ranks below them.
- Repeated n=100 selects two for repeated n=560; exact replication is again
  forced forward.
- R13 and frozen Round-31 identity run twice at n=100 and n=560.
- The matched n=560 winner, exact replication, R13, and frozen Round-31
  identity receive 65,536-token hard-tail evaluation.
- Paired evidence preserves replicate identity. A new robust frontier requires
  improvement over both matched controls and no clear hard-tail reversal.

## Runtime, utilization, and retention

The 91-stage runner is fully resumable. Independent cache and training arms use
one supplied GPU each in waves; vLLM evaluations shard across every supplied
GPU at `.92` memory utilization by default. The progress heartbeat is every 30
minutes. Based on Round 31, two RTX 6000 Ada cards should require roughly
10–18 hours, with generated response length as the main uncertainty.

The round retains adapters, physical package reports, rollout/cache summaries,
frozen selections, generations, and final evidence. Expanded BF16 restores and
multi-gigabyte tensor caches are deleted only after evidence collection.

## Commands

```bash
cd ~/projects/eai-math-kislay
git pull
conda activate eai
unset CUDA_VISIBLE_DEVICES

./scripts/setup_round32.sh
./scripts/run_round32.sh 2,3 data/traces.jsonl
```

If interrupted, rerun the same command. Completed stages are discovered from
their physical outputs and the persisted progress state.

## Result

The exact replication and frozen Round-31 identity adapter both score 972/1120
(`.8679`), versus R13 at 966/1120 (`.8625`). Replication has 59 candidate-only
and 53 R13-only answers (`p=.6368`), and exactly 53/53 flips against frozen
Round 31. The earlier +24-answer result contracts to a non-significant +6.
Scaling to all 685 traces scores 970/1120; no reliability, rescue, or refresh
arm moves the frontier.

The leading diagnosis is a training/deployment mismatch. All arms supervise at
most the first 3,072 response tokens inside 4,096-token sequences, from
temperature-one 8,192-token rollouts. Deployment is greedy plus repetition
penalty 1.20 at 32,768–65,536 tokens. Thus “late” weighting is not late in the
deployed trajectory, and verified rescue often does not supervise the answer or
termination region. Exact evidence and decisions are frozen in
`../../../docs/checkpoints/CHECKPOINT-14.md` and `archived-summary.json`.

Raw examples subsequently confirm two distinct ceilings. Identity candidates
have 64–68 pooled checkpoint truncations versus R13's 55, while 76–83 failures
finish with parsed wrong answers. Stable cases show near-perfect 32k/65k loops
and separately show confident invalid symmetry, counting and geometry
arguments. Repeated nominally greedy invocations also flip 54–62 of 560
correctness labels per model. Round 33 must therefore begin with a determinism
audit and use repeated paired evaluation; any learning premise must target
deployment-matched late trajectory regions or outcome preferences.
