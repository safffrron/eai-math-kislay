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

## Result

Round 27 completed all 34 stages in 18h 02m. The runtime smoke resolved the
Transformers-5 tokenizer API break before the successful invocation, all
frontier hashes validated, and the final reproducible BF16 restores were
deleted. The immutable source is Qwen revision
`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`; exact dataset and snapshot hashes
are frozen in `archived-summary.json`.

### Frozen current-protocol checkpoint

| model | n | accuracy | parse | truncation | mean tokens | acc when finished |
|---|---:|---:|---:|---:|---:|---:|
| BF16 short2500 | 560 | **.943** | .970 | .030 | 7,158 | .972 |
| R13 B base | 560 | **.880** | .961 | .050 | 8,016 | .925 |
| R18 B + grouped JSD | 560 | .852 | .950 | .064 | 7,903 | .910 |
| R18 C answer-tail | 560 | **.916** | .950 | .052 | 7,747 | .964 |

The B result reverses Round 23's `.871/.850` R18/R13 ordering. On the frozen
gate R13 and R18 are `.870/.860`; over the two 65k sampled seeds their means
are `.575/.567`. The grouped-JSD adapter therefore has no robustly reproduced
advantage. This round selects no winner by contract, but R13 is now the safer B
research control because it is smaller, simpler, and leads on the largest
frozen comparison. The C result is stable: replay is byte-exact at the
generation level and its checkpoint score is only `.002` below Round 23.

### Reproducibility and EOS

R18 C replayed exactly: 0/100 responses, finishes, predictions, or correctness
labels changed. R18 B did not: all 100 response strings changed, eight finish
labels changed, and accuracy moved `.860→.890` despite identical requested
settings and seed. A three-point B gate delta is therefore inside observed
execution variance, not evidence of a model improvement.

Explicit versus implicit Qwen stops are causal only when ordinary replay is
stable. C is stable and its explicit/implicit outputs are identical. B changes
under both ordinary replay and the EOS comparison, so its `.860→.900` EOS
difference is confounded. Round 27 therefore establishes **no causal EOS
benefit**; it does establish that both ids are valid and retained by the B
vocabulary.

### Termination and sampled protocol

On the 60 hard development problems, raising the greedy cap from 32,768 to
65,536 tokens moves B `.350→.450` and C `.583→.650`, while truncation falls
`.317→.150` and `.300→.117`. Every truncated row is wrong. The high cap is not
cosmetic; it recovers real accuracy.

Qwen-style 65k sampling is seed-sensitive even with per-request seeds. Across
2701/2702, accuracy ranges are BF16 `.683–.750`, R13 B `.550–.600`, R18 B
`.550–.583`, and R18 C `.667–.717`. Future sampled comparisons must report at
least a range or mean across seeds rather than promote a one-seed maximum.

### Denominator audit

Resolved HF weight files total **9,319,828,096 bytes** and all repository files
total **9,342,907,469 bytes**, versus the historical 8,412,000,000-byte
text-only denominator. R18 B is 19.701% historical but 17.782% of resolved
weights; R18 C is 39.936% historical but 36.046% of resolved weights. If the
grader uses resolved BF16 weight bytes, the old ceilings leave approximately
181.6 MB of B capacity and 367.9 MB of C capacity unexplored. That opportunity
is recorded, not adopted, until the evaluator's exact accounting rule is known.

## Decision

The reset passes operationally but rejects the assumption that all greedy B
runs are deterministic. Before a new method is compared by small deltas, the
next measurement harness must isolate whether the B variance comes from the
30k `allowed_token_ids` mask, vLLM scheduling/kernels, or the restored model.
New global training may proceed in parallel only if selection uses frozen
snapshots, matched controls, and replicated or multi-seed evidence.
