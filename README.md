# CS6013 Efficient AI — Qwen3.5-4B, math domain

Compressing `Qwen/Qwen3.5-4B` for a hidden math benchmark. Weeks 1 and 2 used
two tracks and four repositories per week: **Track 1** (pure size) and
**Track 2** (size, restricted to techniques with a credible CUDA speedup
path), each at 20% and 40%.

Project documentation is organized under **[docs/](docs/README.md)**:

| Area | Entry point |
|---|---|
| Checkpoint history | [docs/checkpoints/](docs/checkpoints/) |
| Weekly submission freezes | [docs/weekly/](docs/weekly/) |
| Plans and decision log | [docs/planning/PLAN.md](docs/planning/PLAN.md) |
| Research and retrospectives | [docs/research/](docs/research/) |
| Workspace operations | [docs/operations/NAMING-CONVENTIONS.md](docs/operations/NAMING-CONVENTIONS.md) |
| Current handoff | [docs/HANDOFF.md](docs/HANDOFF.md) |
| Candidate shortlist / submission history | [Per-bucket reserves and trial alternatives](docs/planning/CANDIDATE-SHORTLIST.md) (updated every round) |
| Round 27 reset | [experiments/rounds/r27_measurement_reset/ROUND.md](experiments/rounds/r27_measurement_reset/ROUND.md) |
| Latest analysis | [Round 43 — A hidden transfer; B candidates, no new algorithmic frontier](experiments/rounds/r43_accepted_discrete/ANALYSIS.md) |
| Failure review | [R43 arithmetic, condition binding and loss/accuracy mismatch](experiments/rounds/r43_accepted_discrete/FAILURE-REVIEW.md) |
| Completed suite | [Round 43 — accepted discrete updates and precision exchanges](experiments/rounds/r43_accepted_discrete/ROUND.md), six new arms, 65 actual generation runs |
| Current priority | [Mid-semester pause, shortlist and safe cleanup](docs/planning/MIDSEMESTER-STATUS.md); no next round/submission yet |
| Full audit review | [R42 all256 questions:77 flagged, original scores preserved](experiments/rounds/r42_constraint_codes/QUESTION-AUDIT.md) |
| Latest fully finalized research checkpoint | [Round 36 / Checkpoint 17](docs/checkpoints/CHECKPOINT-17.md) |
| Next-frontier research | [Round 38: actual-weight learning, global codebooks and matched repair](docs/research/ROUND38-LEARNED-REPRESENTATION.md) |

`docs/generated/RESULTS.md` and `docs/generated/EXPERIMENTS.md` are ignored,
reproducible views. Build them with `python scripts/results.py` and
`python scripts/render_tree.py` respectively.

**4 October 2026: research pauses for mid-semester evaluation.** R43 evidence
is analyzed and logged: A hidden8 has41.07% main /30.00% fresh GSM, versus
CE38.75%/23.38%; family-clustered GSM gain supports hidden8 as the preferred A
candidate. B tile-weight leads main91.96%, KL exchange leads B GSM85.88%,
but neither establishes across-panel dominance over Week5. New A updates
regress despite accepted edits. All14 R43 packages fit; official smoke tests
and new TA instructions are still pending. Cleanup commands preserve packaged
models and evidence. No upload, next round or new narrative checkpoint.
Older summaries below retain their original populations and size rules.

R39's **long-KD A fits at900,750,143 bytes** and reaches67/68 versus its parent
50/47 out of300 on a fresh numeric audit:22.50% versus16.17% mean seed accuracy.
This is a provisional matched A gain, not a comparison to R38's broader Omni
population; both seeds reuse300 questions. B full-solution gains6/8 audit
answers but loses5 main/4 Qwen answers: keep it as a trial alternative, not
the reserve. Prefix repair remains untrained; only16 hard training examples
survive against512 anchors. [R39 numerical record](experiments/rounds/r39_horizon_residual/reviewed-evidence.json).
No scorer, submission or narrative checkpoint changed. The supplied raw
mathematical failures and per-ID flips are now [reviewed](experiments/rounds/r39_horizon_residual/FAILURE-REVIEW.md).
R40 is complete: A solution CE38.83%/hidden KD35.33% versus the same-run
parent22.17% on its numeric DeepMath audit; B unchanged. Current TA-size
eligibility was then unmeasured. R41 now confirms all A packages fit864MB,
but no clear new accuracy frontier; B's larger hard-data pool still loses main.
x_gdn/R34 exceed TA20% after lossless packing. See the current analysis above.
The roughly900.75MB A fits mentioned in historical summaries below refer to
the old research ceiling, not the current864MB submission ceiling.

Historical R38 context: its **direct A artifact fits at 900.751 MB** and reaches 13/100 gate and
29/300 fresh Omni audit: weak nonzero feasibility, with 84% audit truncation,
not a competitive submission. Existing `x_gdn` confirms a neutral-T1 gain:
**138/135 versus 120/117 correct out of 300** across fresh Omni audit seeds.
Neutral main is 504/560 vs 486; Qwen main still favors R34 517/560 vs 511.
Both remain policy-conditional references. B repair was untrained: 36 matched
pairs fell below 128 required. [Reviewed numerical log](experiments/rounds/r38_learned_representation/reviewed-evidence.json).
Submissions are unchanged; next research focuses on A and B, not C sweeps.
The [R38 failure review](experiments/rounds/r38_learned_representation/FAILURE-REVIEW.md)
finds both genuine constraint loss and verifier/data defects. Scores remain
frozen pending a uniform audit; selected excerpts do not justify a corrected
leaderboard. The shortlist preserves useful nonwinning alternatives too.

Checkpoint documents are frozen snapshots. Checkpoint 4 freezes rounds 8–10;
Checkpoint 5 freezes rounds 11–14 and the first weekly submission decision;
Checkpoint 6 freezes rounds 15–18 and the provisional `.896` B / `.946` C
physical frontiers. Checkpoint 7 freezes rounds 19–22: neither frontier moved,
the C mechanism failed independent replication, and local proxy/discrete-grid
refinements were closed before the matched Week-2 bake-off.
Checkpoint 8 freezes Round 24's seven changed-premise closures. Checkpoint 9
freezes Round 25: twelve final premise gates close, direct low-rank code QAT
fails to move B, and only butterfly plus succinct sparse residual retain one
physical promotion each.
Checkpoint 13 freezes Round 31: identity-teacher on-policy GKD establishes a
provisional matched Bucket-B frontier at 984/1120 (`.8786`) versus the same-run
R13 control's 960/1120 (`.8571`), while a matched 65k diagnostic does not
corroborate the gain.
Checkpoint 14 freezes Round 32: independent replication contracts that gain to
972/1120 versus R13's 966/1120 (`p=.6368`) and exactly ties the frozen Round-31
adapter. Scaling, prefix reliability, filtering, rescue and refresh do not move
the frontier.
Checkpoint 15 freezes Round 33: single-process vLLM makes greedy replay exact,
but no adapter beats R13's 493/560 (`.8804`). A post-run audit finds that four
preference arms trained on only one pair after an oversized validation split;
their negative results do not close preference learning. Round 34's
`mlp4_v24k` scores **507/560 (90.54%)**
versus deterministic R13's **493/560 (88.04%)**, and 34/60 versus 29/60 at 65k.
Checkpoint 16 freezes Round 35: AutoRound-200's +3/560 reused-set
lead reverses on confirmation and hard65; all paired-state residuals regress.
Checkpoint 17 freezes Round 36: the selected early-layer graft gains two
paired reused-set answers, then loses 20 on fresh RIMO-N335 (`p=.01193`) as
truncation rises from 152 to 181. R34 remains the retained expanded-budget
candidate. The round also shows that Qwen-card T1 knobs roughly halve
truncation relative to a neutral T1 proxy, while leaving `x_gdn` narrowly open
because it led that neutral proxy but did not receive the frozen fresh audit.
Week 3 was skipped because no new robust submission was available.
The Week-1 Track-1_40 finalization was implemented by
`scripts/run_weekly_checkpoint1.sh`: it writes the real adaptive artifact,
restores it through the submission path, verifies gate/checkpoint quality, runs
the selected model's one sealed holdout, and emits a hashed evidence manifest.

## Submission structure

The canonical TA-facing instructions live in each `Submission01` README in the
dedicated `CS6013` repository. Each starts with the same four-step path:
install, download and hash-check the Hub artifact, restore BF16, then smoke-test
and evaluate. Reproduction is deliberately separated because it is not needed
to evaluate an uploaded checkpoint.

Week-2 submission repositories and model cards are frozen. The historical
Week-1 metadata refresh command is retained only for reproducibility:

```bash
git pull
./scripts/45_refresh_week1_hf_readmes.sh
```

The August 14 clarification permits submissions at any or all of the 10%, 20%,
and 40% targets. One Google Form response may contain at most one Track 1 and
one Track 2 model, both at the same target. A Track 1 artifact may also be used
for Track 2 when its representation has a credible CUDA execution path; the
CUDA kernel itself is not required. Week 1 therefore submits the B model at 20%
and the C model at 40% to both tracks, using one form response per target.

| Bucket | Target | Historical working ceiling | Resolved-weight interpretation | Status |
|---|---|---|---|---|
| **A** | 10% | about 0.84 GB | 931,982,809 bytes | **No viable candidate; paused** |
| **B** | 20% | 1,682,400,000 bytes | 1,863,965,619 bytes | **R34 mlp4_v24k `.9054` provisional; R13 `.8804` smaller fallback** |
| **C** | 40% | about 3.36 GB | 3,727,931,238 bytes | **R18 tail refinement; Week-2 submitted** |

The scoring inverts the usual objective: **there is no reward for being smaller
than your bucket allows**, so every submission should sit just under its ceiling.
Historical rounds retain their 8,412,000,000-byte text-only denominator and
original artifact decisions. Round 34 explicitly adopts the stricter HF
checkpoint reading: the two official BF16 weight files total **9,319,828,096
bytes**, excluding non-weight repository files. Its 20% ceiling is
**1,863,965,619 bytes**, reopening 181,565,619 bytes versus the historical B
ceiling. This accounting interpretation is recorded beside every candidate;
it is not a retrospective change to prior results or a claim of TA acceptance.

## Where things stand

Round 23 completed the matched Week-2 bake-off. At 20%, R18 grouped-JSD wins
checkpoint `.871` versus R13 `.850`; their holdouts tie at `.444/.460`. At 40%,
the frozen checkpoint rule selects the Week-1 block64 artifact `.929` over R18
and R16 `.918/.918`, but R18 wins the 2026 holdout `.603` versus `.492`, with a
paired-significant 8/1 advantage. The documented post-holdout decision chose
R18 C for cross-year robustness. Both R18 models were packaged, cleanly
reconstructed, hash-checked, and published for Track 1 and Track 2.

Round 24 completed its seven-family closure campaign. NanoQuant A and trellis B
passed strong local proxy gates (39–75% lower activation error), then scored
0/12 and 0/30 in whole-model generation. The same-invocation R18 B control
remained healthy at `.886` over 560 problems, so the collapse is semantic, not
an evaluation failure. Checkpoint 8 closes training-free representation
transfer and freezes the next premise.

Round 25 completed the remaining-tree boundary audit. Twelve of fourteen
premises failed their real-Qwen gates. Learned butterfly and succinct sparse
residuals passed relative-error gates, but their absolute NMSE remains
`.211/.118`; each earns one physical promotion, not a frontier claim.

The first direct realized-code experiment is also complete. Four legal
1.6265-GB artifacts trained and serialized the exact integer maps used at
inference. GDN rank8/tail won n=100 at `.910`, then fell to `.861` over n=560
versus `.889` for the same-run R18 control. Conditional accuracy was unchanged;
parse and termination regressed. The direct physical path works, but the tested
low-rank STE proposal and n=100 selector do not improve B. See
`docs/checkpoints/CHECKPOINT-9.md`, `docs/planning/WEEK3-PLAN.md`, and
`experiments/rounds/r25_trajectory_code_qat/archived-summary.json`.

Round 26 completed the final known-space promotion campaign. One matched scalar
A control, two learned-butterfly artifacts, and two binary-plus-sparse-residual
artifacts all fit at 807–824 MB and restored correctly. The local bridge showed
42.85% butterfly and 68.95% sparse activation-MSE improvements, but every model
scored 0/12 with zero parse, 100% truncation, and 32,768 mean tokens. The hybrid
was correctly skipped and no winner was retained. A repository-wide audit then
showed that this closes only the bounded local/PTQ proxy tree—not the global
method space. Round 27 therefore performed a measurement reset before new
research and completed all 34 stages in 18h 02m.

```bash
git pull
conda activate eai
cd ~/projects/eai-math-kislay
unset CUDA_VISIBLE_DEVICES
python scripts/94_cleanup_reset.py --archive-evidence
# Review every printed target, then apply the identical plan.
python scripts/94_cleanup_reset.py --archive-evidence --apply

./scripts/setup_round27.sh
./scripts/run_round27.sh 2,3 data/traces.jsonl
```

Round 27 introduces no candidate and selects no winner. It resolves exact Hub
revisions, freezes local JSONL snapshots, reconstructs the retained BF16/B/C
frontiers, tests deterministic replay and explicit EOS handling, compares 32k
against 65k on the hard development set, runs two Qwen-style 65k seeds, and
reestablishes matched checkpoint baselines. The frozen checkpoint scores are
BF16 `.943`, R13 B `.880`, R18 B `.852`, and R18 C `.916`. C replay is exact;
B replay changes every response and moves three gate points, so small B deltas
are not currently causal evidence. The 65k cap recovers 10.0 B points and 6.7 C
points on the hard set. Full results and hashes are in
`experiments/rounds/r27_measurement_reset/archived-summary.json`.

Rounds 28–30 close exact-grid QAD, changed-representation breadth, and the one
earned structured-recovery depth test without moving R13. Round 30's
continuous-JSD arm moves 3.40% of physical codes and improves its held-out
teacher proxy 37.3%, but repeated n=560 accuracy is `.8268`, below unrecovered
width7296 `.8366` and R13 `.8616`. Exact-code and progressive variants do not
recover the loss. The important result is proxy misalignment after successful
physical optimization, not another code-threshold failure. See
`experiments/rounds/r30_structured_recovery/ROUND.md` and
`docs/checkpoints/CHECKPOINT-12.md`.

Round 31 completed all 83 stages in 7h23m. Identity-teacher on-policy GKD is the
first changed-signal method to improve the matched repeated Bucket-B
checkpoint: 984/1120 (`.8786`) versus R13's 960/1120 (`.8571`), winning both
replicates. The gain comes from finished-answer quality rather than shorter
responses or fewer truncations. It remains provisional: at 65k it scored 23/60
against R13's 25/60, and an older R27 R13 control reached `.880` under a
different invocation. Concise conditioning, adaptive selection, JSD, the
tested response-hidden bridge, and refresh did not survive the funnel. See
`experiments/rounds/r31_onpolicy_frontier/ROUND.md` and
`docs/checkpoints/CHECKPOINT-13.md`.

Round 32 completed all 91 stages in 11h13m. Exact replication and frozen
Round-31 identity tie at 972/1120 (`.8679`), only six answers above R13 at
966/1120 (`.8625`); 59/53 paired flips give `p=.6368`. All-685 scaling reaches
970/1120, while prefix reliability, FiRe filtering, rescue and refresh stop
earlier. The leading diagnosis is that 3,072-token temperature-one training
prefixes do not match greedy+rp1.20 deployment at 32k–65k. See
`experiments/rounds/r32_reliability_opd/ROUND.md` and
`docs/checkpoints/CHECKPOINT-14.md`.

Round 33 completed 89/89 stages in 14h06m. Default same-seed vLLM replay changed
all 100 responses and flipped 18 answers; disabling V1 multiprocessing gave
100/100 exact replay, including a seed change at temperature zero. The
authoritative effective n=560 scores are R13 493/560, frozen R31 484/560, and
the best new candidate 485/560. At 65k the new candidate loses 25/60 to R13's
29/60. Replaying deterministic greedy runs does not double sample size.

The preference population contained only 33 unique failures. Holding out 32
left one training pair in each pure preference arm; the routed arm was mostly
gold anchoring. Training also saw only the first 8k response tokens, not the
actual 32k failure tails. The measured artifacts are rejected, but SimPO,
unlikelihood and true late-trajectory learning remain open. See
`docs/checkpoints/CHECKPOINT-15.md`.

Round 34 finds a physical capacity/vocabulary trade-off worth confirming:
`mlp4_v24k` is 1,776,135,539 bytes, adds fourteen checkpoint answers, and uses
13.61% fewer output tokens. It changes MLP precision, embedding precision and
vocabulary jointly—not a pure MLP ablation or a new algorithm. It exceeds the
historical ceiling by 93,735,539 bytes but leaves 87,830,080 bytes under the
resolved-weight ceiling. W10/W11 attention and BF16 embeddings lose the gate;
activation/Fisher top64 score 501/500, and Fisher top72 ties R13 at 493.
See [the full analysis and CPU-only finish command](experiments/rounds/r34_resolved_precision/ROUND.md).
Future work should confirm the frozen candidate independently and disentangle
the capacity/vocabulary trade-off. The corrected larger-population learning
lane in [the Week-4 survey](docs/research/WEEK4-FRONTIER-SURVEY-2026-08-31.md)
remains open; no next round or submission is built by this logging update.

## Pre-Round-27 reset cleanup

`scripts/94_cleanup_reset.py` supersedes the Week-2 cleanup for the current
workspace. It verifies the exact retained hashes, archives ignored evidence one
round at a time, validates archive contents before deletion, removes only
allow-listed checkpoints/caches, reports unknown paths without touching them,
and writes the receipt required by Round 27.

```bash
python scripts/94_cleanup_reset.py --archive-evidence
# Review every path, then repeat with --apply.
python scripts/94_cleanup_reset.py --archive-evidence --apply
```

bf16 baseline is **8.41 GB / 0.940** (`bf16_rp120`, greedy + rp=1.20 — bf16's
actual optimum; the earlier 0.950 at rp=1.10 matched no run and was retired).

Bucket C's frontier is now the Round-16 **physical**
`c_physical_raw_seed1501`: **3,350,409,198 bytes / 0.932 at n=560**. It packs
and restores the independently replicated row-block-64 allocation, removing
the earlier expanded/physical ambiguity. The matched power-of-two scale codec
scores .923 and is rejected; its paired difference is not significant, but it
offers no size, error, termination, or accuracy advantage.

Week 1 no longer needs to choose between B and C: both eligible targets can be
submitted. The frozen **Week-1** C artifact is 3,350,387,629 on-disk bytes with
a .914 n=560 physical score; the research frontier subsequently moved to the
Round-16 `.932` artifact. B is 1,626,481,790 bytes with a .879 physical score. The
same artifacts are used for Track 2 with explicit packed-CUDA execution notes.
The four Hugging Face repositories are public and package root-level `code.py`
plus its sibling `src/eaimath` runtime alongside each compressed artifact.

The next gain in bucket C costs no bytes. On AIME25 the model answered **19 of
19 finished problems correctly** — every loss is truncation, so the score there
is set by the 32k token cap rather than by its mathematics.

MLP precision is the dominant knob: **mlp 4→5 bits is +11 points for 0.29 GB**,
and no amount of precision elsewhere buys back what mlp@4 costs (`m4l8a8e8`
spends 0.29 GB *more* than `m5l6a8e4` and still scores 3 points lower).

Round 8 confirmed that round-to-nearest was the bucket-B blocker. Exact recipe
`m3l3a8e8` moved from **0.000 RTN to 0.860 GPTQ**. Separately, a corrected
vocabulary curve found no measurable loss down to 30,000 tokens. Composing the
two projected to **1.664 GB**, inside B by 18.5 MB; at the end of that round the
physical embedding and submission representation still had to be built and
evaluated.

Round 9 closed that gap. Its physical zero-fill artifact is **1,664,393,290
bytes**, with exact GPTQ code capture and 18.0 MB of conservative Bucket-B
headroom. It scores **0.780 on the n=100 gate and 0.786 on the n=560 checkpoint
tier**. The broad result is again termination-dominated: `(1 − 0.198) × 0.971 =
0.779`, close to measured accuracy. No-mask and mean-fill controls tie zero fill
on the first 30; the invalid original-row diagnostic improves 0.767 → 0.833.
Together with only 542/660 fully covered prompts, this points to omitted input
rows as the first improvement target, though n=30 is not enough to call the
two-problem difference conclusive.

Round 10 found the limit of that direction. Problem-first 36k improves coverage
from 99.2508% to 99.3803% and wins the gate at 0.810/rp=1.20, but its n=560
score is **0.787 versus Round 9's 0.786**—one problem, effectively tied. The
extra rows cost 15.648 MB and leave only 2.364 MB of B margin. rp=1.25 lowers
truncation but damages accuracy-when-finished, so 1.20 remains final. See
[`experiments/rounds/r10_extensive_ab/ROUND.md`](experiments/rounds/r10_extensive_ab/ROUND.md).

Bucket A remains empty. Clean BF16 controls put both 2× and 4× naive MLP
sharing at **0.000**, proving quantization was not responsible. Round 10 then
tested shared anchors plus rank-16/32/64 follower deltas: every probe scored
0/30, and all factor-8 probes truncated 100%. Training-free sharing is closed.
Round 11 completed an extensive Bucket-A funnel: calibrated 2-bit GPTQ controls,
three ternary allocations, two binary-plus-sparse-residual allocations, and five
residual vector-codebook allocations. All 12 candidates stopped at n=12. Every
nominal A representation scored 0/12 with zero parseable answers. Crucially,
`vq15_uniform` finished 11/12 and `vq1_mlp_protect_gdn` finished 7/12, so A is
not primarily a termination problem. Training-free scalar, sparse-residual, and
vector-codebook paths are closed. Round 12 subsequently showed that short and
balanced learned priors, post-projection MLP LoRA, and Hadamard transforms also
all remain zero accuracy/parse at n=12. Round 13 keeps only five cheap mechanisms
that change the compact representation itself. See
[`experiments/rounds/r11_extensive_a/ROUND.md`](experiments/rounds/r11_extensive_a/ROUND.md).

The finding that shaped everything, **and the floor we later found under it**:
above ~2 GB, compression breaks termination rather than reasoning —
`accuracy ≈ (1 − truncation) × accuracy_when_finished` with
`accuracy_when_finished` ~1.0 down to 1.89 GB. Quantization makes the model
ramble past the 32k cap; it does not make it reason worse.

Below ~2 GB that reverses. Pushing `all3` with `repetition_penalty=1.50` cut
truncation from 0.98 to 0.66 and bought **zero** accuracy — a third of problems
finish and none are right. There, the reasoning itself is gone.

## Retraining data is now available

`accuracy | finished` is 0.94–1.00 for every config **above ~2 GB**, including
the contest sets: on AIME 2025 our bucket C entry answered 19 of 19 finished
problems correctly, losing 11 purely to the token cap. Shortening chains is worth
real points there.

Round 8 generated 685 verified MATH-training traces from 763 problems. The
selected traces average 4,976 tokens and are 40% shorter than each problem's
longest sampled response. This is enough for GPTQ calibration and a first
brevity-SFT or structural-recovery pilot.

Start brevity training in **bf16**, so the prior survives whatever decoding the
graders use, but train the final quantized model too: quantization-induced token
inflation does not exist in bf16 and cannot be removed there alone.

Bucket B no longer needs training to establish viability: calibrated GPTQ
already restored 3-bit reasoning. Round 10 exhausted rows and decoding while
leaving `accuracy | finished` near 0.96, so brevity has now become the next
high-likelihood accuracy lever. Train the restored quantized behavior, not only
bf16, and byte-audit the adapter before spending GPU time.

```bash
python scripts/08_generate_traces.py --num-problems 1500 --k 4   # ~5.5 h
python scripts/09_brevity_sft.py --traces data/traces.jsonl      # ~2 h
```

## Week-1 finalization

On Pandu, physical GPU IDs are passed directly to the runner; do not export a
CUDA mask first:

```bash
git pull
conda activate eai
unset CUDA_VISIBLE_DEVICES
./scripts/run_weekly_checkpoint1.sh 2,3 data/traces.jsonl
```

The run is resumable. It retains the 3.35 GB compressed artifact and restored
HF checkpoint needed for upload and verification; reproducible source/build
intermediates can be cleaned only after the submission is frozen.

The Week-1 submission is complete. Review the explicit checkpoint cleanup
manifest before deleting anything. The post-submission mode additionally
offers the reproducible restored C model and old fixed C fallback:

```bash
python scripts/41_cleanup_checkpoints.py
python scripts/41_cleanup_checkpoints.py --post-submission
python scripts/41_cleanup_checkpoints.py --post-submission --apply  # after review
```

This never deletes by glob. It preserves both final compressed artifacts and
the selected C/B sources needed for Round 15. Expanded HF models are caches and
can be regenerated.

## Workspace organization

Round 15 onward stores raw logs beside its round instead of mixing every run in
`experiments/logs/`. Audit the complete Pandu workspace at any time:

```bash
python scripts/99_workspace_audit.py
```

The audit reports disk use, unknown top-level paths, misplaced Markdown, broken
local documentation links, Git state, and an exact allow-list of reproducible
clutter. After reviewing it, remove only those caches and obsolete generated
root files with `python scripts/99_workspace_audit.py --apply`. It never touches
checkpoints, data, round evidence, submissions, or unknown paths. It also moves
recognized root-level GPTQModel logs into
`experiments/adhoc/logs/gptqmodel_legacy/` and removes the exact frozen Week-1
completion marker; unrecognized files are left in place.

To archive old direct children of the flat log directory, first inspect the
move-only plan. Files modified in the last 12 hours are skipped by default:

```bash
python scripts/46_workspace_hygiene.py --archive-legacy-logs
python scripts/46_workspace_hygiene.py --archive-legacy-logs --apply
```

The organizer moves logs to
`experiments/logs/archive/pre_round15/`; it deletes nothing and never renames a
checkpoint. Existing checkpoint names and historical round names remain stable
because records, sidecars, and resume logic refer to them. New work follows
[`docs/operations/NAMING-CONVENTIONS.md`](docs/operations/NAMING-CONVENTIONS.md), including nested
`checkpoints/r15/` and `.work/r15/` paths.

## Setup

```bash
conda create -n eai python=3.11 -y && conda activate eai
```

```bash
pip install -e '.[vllm]' && pip install flash-linear-attention
```

```bash
python scripts/00_env_check.py
```

Must print `environment OK`. It catches `transformers < 5`, which cannot load the
`qwen3_5` architecture at all.

Round 8 stays in this same `eai` environment. Its setup script repairs the
vLLM/CUTLASS pins, installs GPTQModel without letting pip replace that runtime,
and smoke-tests both APIs:

```bash
./scripts/setup_round8.sh
unset CUDA_VISIBLE_DEVICES
./scripts/run_round8.sh 2,3 data/traces.jsonl
```

Round 11 also stays in that environment. Its setup only fetches a pinned GSQ
source revision for a compatibility audit; it installs or upgrades nothing:

```bash
./scripts/setup_round11.sh
unset CUDA_VISIBLE_DEVICES
./scripts/run_round11.sh 2,3 data/traces.jsonl
```

Round 12 is complete. Its short2500 prior produced new n=560 frontiers in both
C (`m5l6a8e4`: .905 -> **.916**) and physical B (token-predictive W3:
.787 -> **.834**). The 701,760-byte tokenizer predictor beat zero fill by two
points on the same short-source B weights. Balanced training, Paro, Hadamard,
gauge balancing, and every A cold/recovery row failed to beat the relevant
control. Exact zlib auditing found about 101.18 MB of recoverable B bytes.
The complete frozen evidence is in
[`experiments/rounds/r12_learned_cross_band/ROUND.md`](experiments/rounds/r12_learned_cross_band/ROUND.md).

To reproduce its environment check only:

```bash
git pull
./scripts/setup_round12.sh
unset CUDA_VISIBLE_DEVICES
./scripts/run_round12.sh 2,3 data/traces.jsonl
```

Round 13 moved C to .923 and B to **.879** at n=560. Round 14 is now complete:
row-block-64 activation allocation moved C again to **.929**, none of six B
reinvestment probes beat .879, and learned GSQ binary/ternary remained zero at
n=12. The out-of-band four-level control regained partial parse/termination but
no correctness, making global reasoning-aware distillation—not more local GSQ—
the next Bucket-A premise. The setup remains available for reproduction:

```bash
git pull
./scripts/setup_round14.sh
unset CUDA_VISIBLE_DEVICES
./scripts/run_round14.sh 2,3 data/traces.jsonl
```

See
[`experiments/rounds/r14_refinement_gsq/ROUND.md`](experiments/rounds/r14_refinement_gsq/ROUND.md).

Round 15 completed ten quality arms. Independent C block-64 seeds scored
.930/.927, while consensus, block32/128 and boundary blending scored
.912–.920. All four physical B recovery arms scored .832–.841 versus the .879
frontier. Because those B arms changed the adaptation and GPTQ calibration seed
together, the next B experiment first runs unchanged-seed controls. The next C
experiment exports the exact winning codes/scales and closes the expanded to
physical evaluation gap. Reproduce Round 15 with:

```bash
git pull
./scripts/setup_round15.sh
unset CUDA_VISIBLE_DEVICES
./scripts/run_round15.sh 2,3 data/traces.jsonl
```

The round is resumable and deletes expanded C checkpoints and B intermediates.
Full evidence and causal interpretation:
[`experiments/rounds/r15_reasoning_aware/ROUND.md`](experiments/rounds/r15_reasoning_aware/ROUND.md).

Round 16 completed the physical/causal correction in 6h36m. Raw physical C
scores **.932** and becomes the frontier; same-byte power-of-two normalization
scores .923 and is closed. Unchanged B seed 1505 scores .870 versus seed 0's
.857, so seed selection did not cause Round 15's failure. The adapted source
scores .879 before GPTQ and .841 after controlled seed-0 GPTQ; the paired loss
is significant (42 vs 21 flips, p=.011). Merge-then-re-GPTQ recovery is closed.
Full evidence:

[`experiments/rounds/r16_physical_causal/ROUND.md`](experiments/rounds/r16_physical_causal/ROUND.md).

Round 17 completed four physical C arms in 3h38m. None beats `.932`: activation
at 3.359 GB scores `.909`, Fisher at 3.350/3.359 GB scores `.912/.925`, and
tempered Fisher scores `.921`. The activation headroom row loses significantly
to Round 16 (23 versus 10 paired flips, p=.035); Fisher-3359 is statistically
tied but lower (17 versus 13, p=.585). Global bit reallocation and diagonal
Fisher replacement are closed. Fisher remains only a possible ranking signal
for a future **frozen-base, upgrade-only** correction stream. Reproduce with:

```bash
git pull
./scripts/setup_round17.sh
unset CUDA_VISIBLE_DEVICES
./scripts/run_round17.sh 2,3 data/traces.jsonl
```

From another terminal:

```bash
python scripts/49_round_progress.py show --state .work/r17/progress.json
```

Full evidence and decisions:
[`experiments/rounds/r17_fisher_physical/ROUND.md`](experiments/rounds/r17_fisher_physical/ROUND.md).

Round 18 completed the Week-2 checkpoint round and advanced both physical
frontiers. Monotonic answer-tail Fisher upgrades move C from `.932` to **`.946`**
at 3,359,426,040 bytes; the other activation/weight/full-Fisher rankings score
`.909/.911/.925`. A physically charged grouped-JSD rank-8 correction moves B
from `.879` to **`.896`** at 1,657,231,034 bytes; matched hard/KL/mixed objectives
score `.850/.879/.887`. Both wins are positive but not paired-significant, so
they are provisional until replicated. Reproduce or regenerate evidence with:

```bash
git pull
./scripts/setup_round18.sh
./scripts/run_round18.sh 2,3 data/traces.jsonl
python scripts/57_collect_round18.py
```

The suite has 46 resumable stages and an intentionally low-frequency ten-minute
heartbeat. It completed in 8h07 across an interruption/resume. Full design,
mechanism evidence, physical retention and decisions:
[`experiments/rounds/r18_checkpoint_refinement/ROUND.md`](experiments/rounds/r18_checkpoint_refinement/ROUND.md).

Round 19 completed 48 stages in 7h36m and moved neither frontier. Its C rows
score `.914/.923/.927/.923`; all are below the robust Round-16 `.932` and the
best-observed Round-18 `.946`. Independent tail replication, consensus and
tail-plus are paired-significant regressions, so answer-tail Fisher is closed
as a reproducible allocator even though the exact Round-18 artifact remains the
best observation. B rank-8 grouped JSD approximately replicates at `.891`
versus `.896` (p=.784). Rank 14 significantly regresses to `.863` despite lower
training loss; top100/T1 and tail-only recover `.887/.893` but do not win.
Therefore extra uniform rank and training-loss checkpoint selection are closed.
Reproduce or regenerate evidence with:

```bash
git pull
./scripts/setup_round19.sh
./scripts/run_round19.sh 2,3 data/traces.jsonl
python scripts/59_collect_round19.py
```

Full evidence, paired tests, per-dataset diagnosis and decisions:
[`experiments/rounds/r19_replication_distillation/ROUND.md`](experiments/rounds/r19_replication_distillation/ROUND.md).

Round 20 completed 35 stages in 11h29m and moved no frontier. The best row is
the rank-8 top64/T2 uniform control at `.886`, statistically tied to but below
Round 18 `.896`. Top100/T1 reaches `.868/.873`, fixed 2× tail weighting
`.864/.873`, MLP-only rank16 `.864`, and attention/GDN-only rank16 `.880`.
Held-out selection usually chooses step 24/25, but validation differences are
only `2.5e-6–3.8e-5`; checkpoint timing is not the missing gain. MLP-only has
the lowest held-out loss and a paired-significant accuracy regression, proving
that teacher JSD cannot rank different target structures. Attention/GDN-only
has the best termination but not accuracy. All new adapters were correctly
deleted, and the search now leaves LoRA hyperparameters for a different
representation premise. Reproduce or regenerate evidence with:

```bash
git pull
./scripts/setup_round20.sh
./scripts/run_round20.sh 2,3 data/traces.jsonl
python scripts/60_collect_round20.py
```

Full factorial contrasts, held-out curves, paired tests and decisions:
[`experiments/rounds/r20_heldout_structural/ROUND.md`](experiments/rounds/r20_heldout_structural/ROUND.md).

Round 21 completed 38 stages in 14h on one RTX 6000 Ada and moved no frontier.
Nearest-grid projection is closed: its best rows score `.870`, and even at 4×
strength the correction changes no MLP codes, only 103 GDN codes, and 2.114M
W8 attention codes. The exact zero-change GDN control scores `.843` versus the
same body's historical `.879`, directly exposing material run variance. The
adaptive W4 codebooks reduce activation-weighted GDN error by **41.19%**, but
their changed symbol entropy makes the zlib artifact 10.23 MB too large. That
representation remains open only after solving its physical byte cost. Run or
regenerate evidence with:

```bash
git pull
./scripts/setup_round21.sh
./scripts/run_round21.sh 2,3 data/traces.jsonl
python scripts/63_collect_round21.py
```

Full evidence, paired tests and decisions:
[`experiments/rounds/r21_grid_codebooks/ROUND.md`](experiments/rounds/r21_grid_codebooks/ROUND.md).

Round 22 completed 42 stages and moved no frontier. LZMA successfully makes
the full activation-aware AAAC artifact physically legal at 1.666741 GB, but
all five adaptive-codebook rows score `.836–.861` and significantly lose to
Round-18 `.896`, despite 25–43% lower selected local distortion. Local MSE is
therefore closed as a selector for changing GDN representation families.

Stochastic projection changes 1.65–6.58M physical codes without adapter bytes.
Its best seed reaches `.891` and is statistically tied to R18, but the same
gain under another seed scores `.871`; gains are non-monotonic and the
representation seed dominates. It is useful proof that sub-grid updates can be
encoded, not a robust submission improvement. Round 18 remains the observed B
frontier and no Round-22 artifact is retained. Run or regenerate evidence with:

```bash
git pull
./scripts/setup_round22.sh
./scripts/run_round22.sh 2,3 data/traces.jsonl
python scripts/66_collect_round22.py
```

The suite has 42 resumable stages and a ten-minute heartbeat. Full evidence and
decisions:
[`experiments/rounds/r22_entropy_stochastic/ROUND.md`](experiments/rounds/r22_entropy_stochastic/ROUND.md).

Round 9 reuses the surviving Round 8 GPTQ checkpoint and trace pool:

```bash
unset CUDA_VISIBLE_DEVICES
./scripts/run_round9.sh 2,3 data/traces.jsonl
```

It rebuilds only the exact `m3l3a8e8` GPTQ source if that checkpoint was removed.
The runner is resumable and will not regenerate the 685-trace corpus.

After Round 9 has produced the physical source artifact, Round 10 runs both
remaining buckets as one long, resumable job:

```bash
unset CUDA_VISIBLE_DEVICES
./scripts/run_round10.sh 2,3 data/traces.jsonl
```

Budget roughly 4–7 hours on two RTX 6000 Ada GPUs. Evaluation is data-parallel
across both GPUs; each low-rank decomposition build uses the first requested GPU
and the expanded checkpoint is deleted after its measurements are safely merged.
The runner retains only `r08_gptq_m3l3a8e8` and the winning physical B artifact;
the losing artifact, expanded restores, A probes, and interrupted partial builds
are reproducible and removed.

Historical Round 8–10 maintenance used the following narrower tool. For the
current post-submission tree, prefer `scripts/41_cleanup_checkpoints.py` above:

```bash
python scripts/21_cleanup_checkpoints.py
python scripts/21_cleanup_checkpoints.py --apply
```

Unknown paths and the required B source are reported but never deleted.
If Round 10 is currently running, use `--legacy-only --apply`; that mode cannot
select any `r10_*` path and is safe from races with the active runner.

Do not install `gptqmodel` through a combined pip extra: GPTQModel 7.3.2 declares
`protobuf>=7.34`, while vLLM's CUTLASS 4.7 libraries require `protobuf<7`.
`setup_round8.sh` is the audited one-environment installation path. If
`data/traces.jsonl` is absent, the runner generates it on the selected GPUs.

## Running

```bash
# evaluate the base model or any checkpoint (vLLM is ~14x faster than HF)
python scripts/02_baseline_eval.py --backend vllm --datasets gate
```

```bash
# quantization sweep: build + evaluate each config as its own subprocess
python scripts/06_quant_sweep.py --preset frontier
```

```bash
# which recipes actually fit a band, before spending a GPU-hour finding out
python scripts/plan_configs.py --bucket B --vocab 32768 --min-attn 8
```

```bash
# the overnight sweep for buckets A and B (~11 h, resumable)
bash scripts/run_overnight.sh 0
```

```bash
# paired significance test between two runs
python scripts/05_compare_runs.py --a quant_gate_mlp4 --b quant_gate_m4l8a8e4
```

```bash
# regenerate EXPERIMENTS.md after new results land
python scripts/render_tree.py
```

```bash
# did everything we meant to run actually run, and does the ledger agree?
python scripts/status.py
```

Configs are named `m<mlp>l<linear_attn>a<full_attn>e<embed>` — `m4l8a8e4` is MLP
4-bit, Gated DeltaNet 8-bit, full attention 8-bit, embeddings 4-bit. Any such
name works without being predeclared, space- or comma-separated:

```bash
python scripts/06_quant_sweep.py --configs m5l6a8e4,m5l6a8e8 --repetition-penalty 1.20
```

Presets: `gdn`, `full`, `frontier`, `frontier2`, `frontier3`, `bucketC`,
`mlp3_probe`, `bucketB_decoding`, `groupsize3`, `sharing_probe`.

Two knobs beyond bits, both new:

| flag | what it does |
|---|---|
| `--share-mlp N` | ties each group of N MLP blocks (Middle-Cycle; layers 0, 1 and 31 never tied). Counted once in the size report, expanded on disk so vLLM loads it unchanged |
| `--vocab-size N` | restricts generation to the N most useful tokens, measuring what trimming the vocabulary would cost — no tokenizer surgery |

Checkpoints go to `checkpoints/` and are **deleted after evaluation** unless you
pass `--keep`. Each is ~9.3 GB and regenerates deterministically in ~3 minutes,
so keeping them is rarely worth the disk:

```bash
python scripts/07_make_checkpoint.py --config m4l8a8e4 --out checkpoints/m4l8a8e4
```

## Hardware

| Box | GPUs | Notes |
|---|---|---|
| `pandu` | 4 × RTX 6000 Ada, 50.9 GB, sm_89 | shared — assume ≤ 2 free |
| A100 box | 1 × A100 80 GB, sm_80 | for QAT / distillation |

Pin to one GPU with `--device cuda:N`; never `device_map="auto"`, which
pipeline-shards an 8.4 GB model across GPUs for no benefit. `00_env_check.py`
prints free memory per GPU so you can pick idle ones.

**Track 2 portability:** both submitted artifacts use packed integer
weight-only representations with BF16 activations. W3/W4/W5/W6/W8 tiles can be
dequantized inside CUDA GEMM kernels on SM80+; Humming provides a concrete
INT1–INT8 WnA16 path. Zlib is only an at-load storage wrapper and is not claimed
as an inference acceleration technique.

## Results files

Before designing a new round, query the durable experiment memory rather than
relying on recollection or filenames:

```bash
python scripts/experiment_lookup.py "structured pruning"
python scripts/experiment_lookup.py "JSD" --status DEAD
python scripts/experiment_lookup.py "m3l4a8e8" --kind record
```

The lookup searches both maintained method trees, every exact evaluation record,
all tracked round archives, round briefs, and frozen checkpoints. A `DEAD` or
closed match may be reopened only by stating the changed premise and its new
falsifier. An exact configuration is never rerun merely because a later round
forgot its name.

`docs/generated/RESULTS.md` and `docs/generated/EXPERIMENTS.md` are **build
artifacts and are not tracked**—both are fully derived, and both used to collide
on every pull because two machines regenerated them. Rebuild either any time:

```bash
python scripts/results.py && python scripts/render_tree.py
```

Source of truth is one small JSON file per checkpoint under
`experiments/records/`. Two machines recording different results write different
files, so git merges them without a conflict — verified. Nothing needs to be
hand-edited, and neither side has to remember not to touch a shared file.

Live per-run `summary.json` files are also **not tracked**. They are resumable
machine-local outputs, just like generations and logs; tracking them makes a
later pull collide with the file that the GPU server already produced. When a
round is recorded, any raw summary worth retaining is committed beside the run
as `archived-summary.json`. The archive, compact record, and `ROUND.md` are the
durable evidence; the live `summary.json` remains untouched on the machine that
ran the experiment.

## Layout

```
src/eaimath/
  model.py         load / inspect / parameter budget / save checkpoints
  quantize.py      group-wise fake-quant + analytic size accounting
  pack.py          real bit-packing — verified 0.0% vs the analytic sizes
  sharing.py       MLP layer tying — bucket A's structural lever
  vocab.py         vocabulary trimming: keep-set selection + the masking probe
  buckets.py       the three submission bands and their ceilings
  data.py          benchmark registry (gate / checkpoint / holdout tiers)
  generate.py      HF batched generation with termination bookkeeping
  vllm_backend.py  vLLM generation (default for eval)
  evaluate.py      eval loop + the three metrics
  answers.py       \boxed{} extraction + math equivalence
  ledger.py        per-checkpoint records -> docs/generated/RESULTS.md
docs/
  README.md        documentation index
  checkpoints/     frozen research checkpoints
  weekly/          immutable submission freezes
  planning/        plans and decision log
  research/        retrospective and idea trees
  operations/      naming and retention rules
  generated/       ignored reproducible result/tree views
scripts/           numbered entry points, run in order
experiments/
  records/         one JSON per checkpoint (source of truth, merge-safe)
  rounds/
    r05_gdn_depth/
      ROUND.md         what was asked, what came back — tracked
      logs/            raw subprocess output — gitignored
      quant_*/
        summary.json          live/resumable output — gitignored
        archived-summary.json tracked evidence snapshot, when retained
reference/         course starter template, unmodified
```

Runs are filed by round. `06_quant_sweep.py` writes into
`experiments/rounds/<round>/` — each preset declares its round in
`07_make_checkpoint.py:PRESET_ROUND`, or pass `--round` explicitly. To sort an
older flat `experiments/`:

```bash
python scripts/organize_experiments.py --apply
```

The console during a sweep shows results only; everything vLLM prints goes to
`rounds/<round>/logs/<run>.log`. Sweeps are resumable — a run that already has a
`summary.json` is skipped, so a night that dies at 3 a.m. picks up where it
stopped. Never force-add that live file; copy it to `archived-summary.json` when
filing durable evidence.

## Gotchas

- **vLLM cannot load a text-only Qwen3.5 checkpoint**
  ([vllm#39231](https://github.com/vllm-project/vllm/issues/39231)) — it requires
  `Qwen3_5ForConditionalGeneration`. Checkpoints therefore keep the multimodal
  wrapper on disk; the vision tower and MTP head are excluded from quantization
  and from the scored size.
- **`save_pretrained` does not write** `preprocessor_config.json`,
  `video_preprocessor_config.json` or `chat_template.jinja`. `save_checkpoint()`
  copies them; without them vLLM fails to load.
- **`lm_head` is tied to `embed_tokens`** — summing the state dict naively
  double-counts 1.27 GB. Accounting dedupes by storage pointer.
- **`causal_conv1d` will not build here** (torch cu130 vs system CUDA 12.8). vLLM
  uses its own fused Triton/FLA kernel, so this only affects the HF backend.
- **Noise floor is ±5 points** on n=100 unpaired. Use `05_compare_runs.py`.
