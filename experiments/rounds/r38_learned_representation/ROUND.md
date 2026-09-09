# Round 38 — learn the representation, then test reasoning

Status: **running/interrupted; direct A reached 512 updates in its first group,
then failed the exact-export guard; no accuracy result yet**.
No new result, submission or narrative checkpoint.
Research and prior-art review: [full note](../../../docs/research/ROUND38-LEARNED-REPRESENTATION.md).

Runtime update: Pandu completed setup, data freeze, shared extraction and both
B restores (5/63), then stopped before A construction/training because
`list(BatchEncoding)` inserted string keys into the token-ID sequence. The
fix reuses the existing exact-ID normalizer and adds a real, offline tokenizer
case to mandatory setup smoke. At that interruption no model results existed; the frozen data,
restores, experimental settings and completed stages remain valid. Resume
with the same runner command after pulling the patch; no cleanup is required.

September 9 follow-up: `learn_direct` reached group-1 steps 128/256/384/512
with logged training NMSE 0.167351/0.092344/0.074127/0.067455, then stopped
on forward/export mismatch `4.656612873077393e-10`. This is training loss,
not held-out accuracy or a frontier gain. Arithmetic straight-through
expressions suffered floating-point cancellation. Custom autograd forwards
now return the actual BF16 codebook values directly while preserving the
intended master and scaled-centroid gradients; the exact-export guard remains
unchanged. Near-zero-centroid regression coverage is included in mandatory
setup smoke as well as unit tests.

The runner previously buffered a parallel worker's failure until its sibling
finished. It now immediately prints the exit status, log path and traceback,
repeats failed-worker names in heartbeats, and records successful parallel
stages even when another worker fails. Independent workers can finish, but
the failed batch cannot advance. The failing first group was not saved and
must repeat its 512 updates; already committed groups and preprocessing are
reused. Stop an old active runner before launching the patched one. No artifact
deletion, changed training budget, or relaxed export tolerance is required.

## Questions and arms

The primary question is whether A failed because the representation cannot
support Qwen math, or because previous experiments largely compressed first
and attempted small repairs afterward. The secondary question is whether B
benefits from verified continuations at genuinely failed student prefixes.

| Arm | What changes | What stays fixed |
|---|---|---|
| A cold | Untrained learned-centroid-format initialization | Final code format and source |
| A direct-local | Train final ternary MLP/GDN and 3-bit full attention immediately | Three sweeps, 512 updates per four-layer group per sweep |
| A progressive-local | 4-bit → 2-bit body → ternary body; full attention 4 → 3 → 3 bits | Same examples, ordering, update count and final format as direct |
| A direct | Direct-local plus 256 end-to-end codebook-KL updates | No adapter; physical codebooks are updated |
| A progressive | Progressive-local plus identical global tuning | Same global objective/budget as direct |
| A 2-bit bridge | Progressive stage-two artifact, measured before final precision | Explicitly **not** claimed to fit A |
| B full-solution | Learn verified BF16 solutions from the original question | x_gdn base, rank-8 MLP/GDN adapter, four epochs |
| B prefix-repair | Learn verified BF16 continuations after exact failed student tokens | Same teacher, questions, anchors and supervised-token count |
| R34 and x_gdn | Unchanged physical references | Paired prompts, seeds and generation settings |

This is ten evaluated candidates/controls at maximum, including six A
variants/stage controls, two B learning arms and two retained B references.
The two B learning arms are skipped if the matched failure population is too
small. A generation advances through a coherence funnel; this is not ten
unconditional 560-question runs. Extra direct/progressive intermediate
artifacts are saved as training diagnostics, not additional tuned candidates.

## A implementation and budget

The unit is four native Qwen decoder layers: three Gated DeltaNet layers and
the next full-attention layer. Every eligible weight in that group has a
trainable FP32 latent value; assignments can change, and per-group centroid
values train too. Nearest-centroid assignments use a straight-through
gradient. All eligible layers across the model enter the current precision
stage before group training starts. Inputs are captured from the compressed
student prefix; targets come from the unchanged BF16 source on the same IDs.

Loss matches all four residual-stream boundaries, with double weight at the
last boundary. This is not direct recurrent-state supervision or a new
stability theorem. Native no-cache forwarding supplies the actual masks and
rotary arguments. The current group alone owns full-weight optimizer state.

Final body entries have three independently learned BF16 values per group
of 512 weights. Five ternary symbols occupy one physical byte (1.6 bits per
weight before codebooks). Full-attention entries have eight values and dense
3-bit codes. Small dynamics (`A_log`, `dt_bias`, convolution, `in_proj_a/b`),
norms and biases remain BF16. Input/output embeddings use the retained
30,000-row 8-bit plus token-predictor representation, applied **during
training**, not only at export. Every text tensor, alias, predictor, retained
ID and centroid is in the artifact; restoration cannot borrow omitted text
weights from the BF16 source.

After local training, global tuning fixes assignments and updates codebooks
through the entire model. It uses teacher-forced full sequences, 64 selected
later positions per update, and KL over the retained vocabulary. It is not
free-running RL. Preserve local and global artifacts to diagnose whether
global tuning changes actual generation quality.

Each learned arm has 8 groups × 3 sweeps × 512 local optimizer updates =
**12,288 local updates**, plus 256 global updates. Up to 512 distinct
answer-verified DeepMath problems are truncated to 1,536 tokens; at least 256
must survive verification. Validation uses 32 of the separately frozen 64
problems. Unique-token counts are reported separately from repeated
group/sweep exposure; these are not billions of distinct tokens.

The resolved A ceiling is **931,982,809 bytes**, not the historical 840 MB
conservative ceiling. Final eligibility uses serialized bytes, not just tensor
estimates. Forward/export BF16 equality is tested for each locally learned
entry. The two-bit bridge is an out-of-band diagnostic. A size rejection is
recorded as an experimental outcome, not an excuse to stop all other arms.

## B data and learning

Freeze 1,024 new DeepMath problems before rollouts, with topic/difficulty
stratification. Sample x_gdn once at neutral T1/32k, keeping exact prompt and
response IDs. For each failed problem, the same BF16 source tries a full
solution and continuations after 128 or 512 student-generated tokens. Each
attempt gets its own 32,768-new-token cap. No gold answer or hint is placed
in the teacher prefix. Final-answer agreement and normal termination are
required. This is a bounded unprivileged prefix rescue, **not an implementation
of PAST or Canvas PSD**.

Only questions with both a verified full solution and a verified repair enter
the paired comparison. Require at least **128 distinct matched failures** and
32 correct anchors. Anchors are capped at half the failure count (about a
third of records), preventing a repeat of R37's nine-failure/247-anchor pool.
Split by question, not by window. Each pair supervises the same 128–512 kept
tokens from the initial decision segment; failed prefix tokens have no label.
The complete reached prefix is replayed without a recurrent cache split.

Both arms use the same rank-8 MLP/GDN module list, LR 1e-5, four epochs,
gradient checkpointing and FP32 adapter factors. The complete base + adapter
+ retained-ID bundle must fit **1,863,965,619 bytes** before evaluation.
No same-data hyperparameter sweep or post-hoc epoch selection is included.

## Data isolation and evaluation

Data repositories are pinned to commit hashes on the first preparation run.
Historical local question snapshots and traces are excluded using normalized
five-token shingles with a conservative 70% containment cutoff. Training
examples are also rejected against the new audit pool and each other. This
is lexical near-duplicate filtering, **not certified semantic or pretraining
decontamination**.

Omni-MATH-2 supplies 400 untagged, answer-parseable questions: 100 development
and 300 sealed audit. Known AIME/HMMT/MATH500 sources and historical local
matches are filtered. The Hub split is named `train`, but we use it only as
an evaluation source. The population is frozen before any model score.

All generation uses thinking mode, temperature 1 and **32k per response**.
Both transparent policies from R37 remain: neutral (top-p 1, top-k disabled,
no presence/repetition penalty) and Qwen (top-p .95, top-k 20, presence 1.5).
The latter is a sensitivity check; TA penalties are still undisclosed.

- A: 24-question signal, then existing gate if at least 2/24 correct; final
  A variants reaching 10% gate accuracy get a 300-question Omni audit. This
  permissive gate asks whether A has become useful at all, not whether it
  already beats B. The bridge never earns an A promotion.
- B references and trained arms: Omni development plus 560-question main
  under both policies. Nominate at most one learned B arm before audit: at
  least two more development answers than x_gdn, neutral main loss no worse
  than two answers, Qwen main loss no worse than three.
- R34, x_gdn and the nominated B arm: sealed Omni audit at seeds 3810 and
  3820. Seeds reuse the same 300 questions; do not report 600 independent
  questions. Log per-seed paired flips and inspect failures, not only means.

No runtime candidate is declared a new frontier automatically. A failure
taxonomy and question/answer/head/tail excerpts are included in the collector.
The actual mathematical cause still needs human/assistant review of solutions.

## Execution

```bash
cd ~/projects/eai-math-kislay
git pull --ff-only
conda activate eai
unset CUDA_VISIBLE_DEVICES
./scripts/setup_round38.sh
./scripts/run_round38.sh 2,3 data/traces.jsonl
```

The runner records **63 stages**, with nested 24-group progress for each
learned A arm. One A training arm runs per physical GPU. With one GPU they run sequentially;
three GPUs are accepted but the two-arm learning phase cannot use all three.
Generation shards across all supplied GPUs at 92% vLLM memory utilization.
Training allocates what its tensors need rather than reserving useless memory.
Progress prints at phase/group boundaries, every 128 local updates and every
30-minute runner heartbeat. Details remain in per-worker logs.

Planning estimate on two 48 GB Ada GPUs: **roughly 3–6 days**, highly uncertain
until real stage throughput is measured. A has 24,576 local optimizer updates
across both arms. B may need thousands of long generations before formal
evaluation. The estimate is not a measured runtime or a guaranteed minimum.
Allow approximately **250 GB** of temporary free disk for master-weight stage
snapshots, restored models, data and evidence. Do not remove R38 learning
files while A is active. Retention can be reduced after reviewing results;
raw generations are always preserved.

If interrupted, rerun the same command with the **same GPU count** (physical
IDs can change). Completed A groups and completed repair problems are reused;
an interrupted B training arm restarts its bounded four epochs. Input hashes
are frozen. Runtime evidence is ignored by Git and will not collide with a
later reviewed archive on `git pull`.

```bash
python scripts/166_collect_round38.py
```

Paste `experiments/rounds/r38_learned_representation/runtime/final-evidence.txt`
and `failure-examples.json` afterward. No new checkpoint document or submission
is created by this runner.

## Local verification boundary

CPU tests exercise real tiny Qwen3.5 hybrid forward/backward, learned-codebook
serialization equality, latent-weight and centroid gradients, whole-model
checkpointed codebook gradients, and PEFT prefix-label training. Shell syntax
and Python compilation are checked. The actual 4B CUDA memory use, dataset
yield, long training stability and accuracy have **not** been tested locally.
