# R43 research decision: optimize real edits, not latent displacement

**Outcome, 4 October2026:** [measured review](../../experiments/rounds/r43_accepted_discrete/ANALYSIS.md).
The accepted-update methods did not establish a new frontier. A's center
loss improved while generation regressed; code edits were real and harmful.
B exchanges fit and make real allocation changes, but gains are inconclusive.
Retained A hidden8 benefits from new independent transfer evidence. Research
pauses for mid-semester; the following is the original rationale, not success evidence.

22 September2026. Built, awaiting GPU evidence.

## Evidence and hypothesis

R42's movable-code treatments collapsed in training before export; the exact
long constant-LR recipe is rejected. Quantizer round-trip checks and real code
changes rule out “nothing moved” as its explanation, but do not establish
that the STE itself is the sole cause. Fixed-code training also regressed in
math despite lower teacher-forced loss. Therefore acceptance on calibration
loss is a safety/control mechanism, **not a sufficient success criterion**.

[PV-Tuning](https://arxiv.org/abs/2405.14852) argues for optimizing discrete
assignments and continuous values rather than relying solely on STE. Its
[paper](https://arxiv.org/html/2405.14852v2) motivates restricted-subspace
gradient-based updates. R43 borrows that principle, but uses our scalar
codebooks, sparse candidate ranking, measured finite-probe acceptance and
native Qwen hybrid decoder. It does not inherit the paper's restricted
convergence results or reproduce its vector-quantized Llama/Mistral outcomes.

Our testable question is: can **small accepted changes in the actual decoded
model** improve A where unbounded latent updates failed? Role-specific MLP
and gated-delta arms distinguish broad capacity adaptation from damaging the
recurrent state machinery. A fixed-code centroid control detects whether any
gain simply comes from the changed natural-data mix and bounded updates.

B uses the same accept/reject principle at a different scale: exchange whole
calibrated MLP precision assignments. This preserves working quantizers and
the byte limit while measuring the full network's loss, instead of assuming
weight SSE or input variance ranks mathematical damage. Two objectives test
teacher imitation against imitation plus complete-solution likelihood.
No external benchmark is used for an exchange, and no inference ensemble or
answer lookup is added.

## Why new measurement matters

The [full R42 question audit](../../experiments/rounds/r42_constraint_codes/QUESTION-AUDIT.md)
flags77/256 rows. Twelve of B whole-weight's14 net audit losses occur among
them; A fixed+constraint still loses12 net answers on the179 unflagged rows
over two seeds. These are post-hoc diagnostics, not grounds for deleting bad
scores from the historical leaderboard.

[GSM-Symbolic](https://machinelearning.apple.com/research/gsm-symbolic)
provides controlled variations of arithmetic word problems. R43 uses original
base and extra-clause P2 questions, four instances per matched family, never
for learning. The [official dataset](https://huggingface.co/datasets/apple/GSM-Symbolic/blob/93b5b3758d9d9841ffe81d6cd2ae2b030685b078/README.md)
documents family/instance IDs and numeric answer fields. Cluster uncertainty
by original family; do not inflate evidence by counting all variations as
independent. Our stochastic TA-style prompt is deliberately not the paper's
greedy8-shot protocol, so published scores are not directly comparable.

## Gates and interpretation

1. Native gradients and decoded exports must match the actual inference model.
2. Proposals must make real symbol/centroid changes; no-op arms do not earn a
   long continuation.
3. Catastrophic validation/dev regression stops an arm before broad generation.
4. Exact physical containers determine A/B eligibility, not nominal bit width.
5. Main-set gains need corroboration on external transfer, with uncertainty
   and paired failures. Calibration improvement alone does not advance the frontier.

If accepted codes do not transfer but the centroid control does, do not claim
code reassignment worked. If GDN-only fails but MLP-only improves, preserve
state dynamics and focus capacity changes. If all proposals are rejected,
report a failed search neighborhood—not that all discrete optimization is
exhausted. If both B searches underperform unchanged B whole/tile, retain the
parents; no forced “new best.” This finite round does not exhaust the trees
or justify any universal comparison with published compression methods.
