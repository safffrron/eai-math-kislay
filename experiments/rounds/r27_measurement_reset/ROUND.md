# Round 27 — measurement and provenance reset

Round 27 deliberately introduces **no new compression method** and selects no
winner. It resets the experimental substrate before Round 28.

## Why this round exists

Rounds 15–26 optimized increasingly local variations around the same R13/R18
representations. At the same time, the repository used a conservative 8.412 GB
denominator, reopened its nominal 2026 holdout, loaded mutable Hub revisions,
and relied on implicit vLLM stopping configuration. Historical scores for exact
or closely related artifacts moved by several points. Another compression arm
would compound those uncertainties.

## Frozen assets

The cleanup retains only:

- `checkpoints/r14_qwen3.5_short2500` — exact BF16 source;
- the R13 `.ptz` artifact, metadata and 30k keep ids;
- the R18 grouped-JSD adapter and charged package;
- the R18 answer-tail 40% artifact and metadata.

Raw logs, generations, live summaries and reports from completed rounds are
archived and checksum-verified before their original paths are removed.
Checkpoint deletion is an explicit allow-list. Unknown paths are reported and
left untouched.

## Reset questions

1. What exact model and dataset revisions produced the evaluation?
2. What are the actual HF weight-file and full-repository denominators?
3. Are current-protocol greedy runs exactly reproducible?
4. Does forcing both Qwen stop ids (`248044`, `248046`) change termination?
5. Are rankings stable between the historical 32k/rp1.20 protocol and Qwen's
   sampled thinking settings?
6. How much of the hard-set loss is recovered by a 65,536-token cap?
7. Do R18 B/C still beat R13/BF16-relative controls on one immutable snapshot?

## Evaluation matrix

- BF16, R13-B, R18-B, R18-C on frozen gate and checkpoint snapshots;
- exact same-seed deterministic repeats for R18 B/C;
- explicit versus implicit EOS comparisons for R18 B/C;
- 65,536-token hard-termination probes for R18 B/C;
- two independent seeds of Qwen-style sampling at a bounded 65,536-token cap
  for all four models. This uses Qwen's temperature/top-p/top-k/presence
  settings but is not mislabeled as the full 81,920-token recommendation.

The old gate, checkpoint and 2026 sets are all labeled **development** in the
provenance lock. The 2026 snapshot is frozen for audit but not evaluated and may
not select a Round-27 model. A genuinely new sealed set must be created after
the reset and before new method selection.

## Decision contract

Round 27 passes only if artifacts and snapshots hash correctly and the full
evidence matrix completes. Non-exact deterministic replication or meaningful
explicit/implicit EOS differences are findings, not runner failures. They must
be resolved before comparing new compression methods.

No denominator is silently adopted. The collector reports every artifact under
the historical text-only, resolved weight-file and full-repository hypotheses;
TA clarification remains authoritative.
