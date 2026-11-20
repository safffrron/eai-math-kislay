# On-policy distillation reliability survey — 27 August 2026

## Why this search was reopened

Round 31 is the first post-reset method to improve the matched repeated
Bucket-B checkpoint: identity-teacher on-policy reverse KL gains 24 answers over
1,120 matched rows. The gain survives both checkpoint replicates but reverses
slightly on the 60-problem 65k diagnostic. That earns replication and a changed
supervision signal; it does not justify another generic LoRA or learning-rate
sweep.

## Primary-source findings

- [Rethinking On-Policy Distillation](https://arxiv.org/abs/2604.13016) argues
  that OPD depends on thinking-pattern compatibility and on the teacher adding
  useful capability along student-visited trajectories. This supports retaining
  the identity teacher and treating Round 31's failed concise teacher as a
  changed-behavior failure, not a rank failure.
- [IW-OPD](https://arxiv.org/abs/2606.22600) uses cumulative unsigned
  teacher/student discrepancy to emphasize the reliable prefix before the two
  policies diverge. It reports gains up to 6.9 AIME25 points.
- [PW-OPSD](https://arxiv.org/abs/2605.21606) provides a deliberately competing
  hypothesis: later positions can carry more useful trajectory information.
  Round 32 therefore tests matched early- and late-position weights rather than
  importing one conclusion unchallenged.
- [FiRe-OPD](https://arxiv.org/abs/2606.02684) combines trajectory filtering
  with entropy-derived soft token weights. The project port retains Round 31's
  exact local-support reverse KL, filters the lowest teacher-confidence
  quartile, and changes only gradient allocation.
- [Relay-OPD](https://arxiv.org/abs/2607.26057) intervenes when a student
  trajectory enters reflection failure. [ReOrder-OPD](https://arxiv.org/abs/2608.10905)
  likewise links teacher continuation reliability to training value. A faithful
  token-level implementation would be a new system, so Round 32 uses only a
  bounded outcome-routed bridge: replace a failed student trajectory when the
  independently generated teacher trajectory is verifier-correct.

## Frozen implementation decision

Round 32 is a seven-candidate causal matrix on the same physical R13 artifact:
new-seed exact replication, all-data scaling, early-prefix weighting,
late-position weighting, FiRe-style filtering/weighting, outcome-routed rescue,
and a genuine second identity-policy iteration. R13 and the frozen Round 31
adapter are rerun at every promoted tier.

The exact replication is mandatory through repeated n=560. Small-tier ranking
cannot remove it. Every arm is physically charged, generation alone promotes
models, and the matched winner plus replication and controls receive the 65k
hard diagnostic. This distinguishes method reliability from a lucky rollout,
winner's curse, and invocation drift.

## Explicit non-claims

The IW, late-position, and FiRe arms are project-native tests of their changed
signals, not full reproductions of the cited training systems. The rescue arm
is not Relay-OPD or ReOrder-OPD: it routes whole verified trajectories and does
not detect or repair a token-level reflection point. A positive bridge would
earn that more expensive implementation; a failure closes the coarse rescue
premise first.

The executable contract is in
[`experiments/rounds/r32_reliability_opd/ROUND.md`](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r32_reliability_opd/ROUND.md).
