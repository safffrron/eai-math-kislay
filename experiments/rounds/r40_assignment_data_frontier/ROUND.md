# Round 40 — global assignment learning and independent hard-example recovery

Status: **COMPLETE — reviewed 15 September 2026. Strong matched A audit gain;
B reserve unchanged; current TA-size eligibility unmeasured for new arms.**

## Reviewed outcome

All eight training arms report `complete`; all 49 planned evaluation invocations
are present, covering 12,640 response rows and 214,472,678 generated tokens.
The supplied terminal log ends `ROUND 40 COMPLETE`. The earlier block-QAT OOM
is resolved: its repaired memory policy completes 2,048 steps and exports a
physical artifact. No full-round rerun is warranted by these results. These
are not 12,640 independent questions; the suite repeatedly evaluates shared
populations. The supplied tail does not establish full wall-clock duration.

Sources: [unchanged evidence](reviewed-evidence.json),
[derived paired metrics and input hashes](reviewed-response-metrics.json),
[selected raw excerpts](reviewed-failure-excerpts.json), and
[mathematical failure review](FAILURE-REVIEW.md). Runtime output names remain
untracked; reviewed filenames avoid overwriting server-generated evidence on
the next pull. No submitted files, grades or narrative checkpoint were changed.

### A: useful improvement, with a precisely bounded claim

Fresh audit: 300 numeric-answer DeepMath questions, difficulty 6.5–8.5, two
seeds on the **same questions**. New training and audit share a source but
exclude overlapping IDs/text. This is not semantic/pretraining decontamination.
R39's previous audit was Omni: compare same-run controls below, not percentages
across those two populations. All rows use neutral temperature1, thinking,
32,768 output tokens and the research vocabulary mask; not the full-vocabulary
Week5 official serving contract.

| Model | Gate /100 | Exposed dev /100 | Audit seed4010 /300 | Seed4020 /300 | Audit mean | Truncation mean | Mean output tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| R39 long-KD parent |26|8|69|64|22.17%|62.33%|28,426|
| R40 repeat KD |16|12|—|—|—|—|—|
| R40 diverse KD |20|17|—|—|—|—|—|
| **R40 diverse KD + solution CE** |18|20|129|104|**38.83%**|**11.33%**|**19,823**|
| **R40 hidden-state KD** |24|14|113|99|**35.33%**|25.67%|23,802|
| R40 rotating-block QAT |20|13|—|—|—|—|—|
| R39 short-KD control |—|—|48|44|15.33%|74.00%|29,143|
| R39 answer-CE control |—|—|67|82|24.83%|52.67%|26,393|

Nomination was frozen before the fresh audit: equal gate/dev sum, then dev.
CE and hidden tie at38 total; diverse KD is37 and narrowly misses. No new arm
beats the parent's gate26. Adopt CE/hidden as **provisional fresh-DeepMath A
references**, not universal winners or certified 10%-size submissions.

Paired question-cluster bootstrap (50,000 draws, RNG4040; seed results averaged
within each question): CE gain **+16.67pp, 95% interval [+12.33,+21.00]**;
hidden **+13.17pp [+9.33,+17.00]**. Both gain on each seed separately. CE loses
15 previous successes in each seed but gains75/55; hidden loses16/13 and
gains60/48. These are substantial changes, not a one-question gate fluctuation.
Intervals condition on two seeds and this noisy source; they do not certify
out-of-domain or official hidden-test improvement. Nominees were preselected,
but multiple exploration and source effects remain. CE versus hidden is only
**+3.50pp [-0.17,+7.17]**: keep both, rather than declaring hidden dominated.

Across600 responses, CE changes correct133→233, wrong truncated369→67, and
wrong finished (including unparsed)98→300. Of130 newly correct responses,
111 previously exhausted the budget and19 previously finished wrongly;
30 old successes are lost. It also converts206 wrong truncated responses to
wrong finished. Thus better termination is a major mechanism, **not the entire
achievement and not proof of reliable reasoning**. Mean output length falls
30.27%. Correct-but-truncated counts are5→1; these are not counted as failures
by the frozen verifier. The taxonomy is internally consistent for all49 runs.

### Training interpretation: data/objective matter more than extra iterations

Each A arm starts at the identical R39 parent; 2,048 updates, context8192,
256 sampled completion positions, centroid LR1e-5, seed4003. Repeat uses512
old examples; others use2,048 new examples. All select step2048, not step0.
Fresh source validation128 uses the same KL+0.5CE selector for every arm.

| Arm | Final validation KL | Final validation CE | Common validation objective |
|---|---:|---:|---:|
| Initial parent |.144592|.410899|.350041|
| Repeat KD |.141531|.405685|.344373|
| Diverse KD |.126183|.398307|.325337|
| Hidden KD |.126286|.401817|.327194|
| Block QAT |.126484|.399326|.326148|
| Diverse solution CE |.134362|.346072|.307398|

CE trades some teacher-KL fidelity for considerably better target likelihood
and generation. Optimizing minimum KL alone would miss this. “Answer CE” is
the historical arm name: implementation supervises sampled tokens throughout
**complete verified solutions**, not exclusively the boxed final answer.
Answer-verified does not mean every reasoning step is verified.

Hidden supervision is a nonzero cosine loss on normalized final decoder states,
not direct supervision of all GDN recurrent states. Its improvement over the
parent does not isolate hidden loss from fresh data; **plain diverse KD lacks
the same fresh audit**. The audit gain therefore supports the complete recipes,
not a causal claim that hidden loss alone is responsible. This is one useful
small missing control, not justification for another large parameter sweep.

Block QAT updates one native layer's masters for64 steps, rotates through32
layers once, and globally trains centroids. Per-matrix mean assignment changes
are only0.01165% for MLP,0.01143% for GDN and0.80945% for full attention.
These are unweighted matrix means, not global parameter fractions. Masters
start at decoded weights, centroid gradient scaling also changes, and no fresh
audit was earned. Close this **weak one-pass recipe** for immediate repetition;
do not call full global QAT or substantial discrete reallocation exhausted.

### B: no audit gain; hard-example acquisition is still the bottleneck

| Model | Gate /100 | Dev /100 | Neutral main /560 | Qwen main /560 | Audit seeds /300 | Audit mean | Audit truncation |
|---|---:|---:|---:|---:|---|---:|---:|
| x_gdn reference |95|25|495|513|228 /232|76.67%|10.83%|
| R39 full-solution adapter |96|31|503|512|223 /235|76.33%|8.83%|
| R40 full uniform |95|28|499|512|227 /226|75.50%|11.17%|
| R40 full balanced |92|27|492|512|220 /212|72.00%|17.17%|
| R40 repair balanced |88|23|496|—|not nominated|—|—|

Uniform's paired audit change is−1.17pp, interval[−4.17,+1.83]; balanced is
−4.67pp [−7.83,−1.50]. The latter raises mean output length17,291→18,898 and
loses more answers to truncation. R39 prior is essentially tied on this audit
(−0.33pp [−3.33,+2.67]); its+8 neutral-main answers are a separate mixed-policy
observation, not a new robust reserve. Keep **x_gdn** as neutral/hard-math
research reserve and R34 as the established secondary-policy alternative.

Removing the full/repair intersection produces31 full-solution and34 repair
IDs out of204 source failures:11 full-only,14 repair-only,20 both,159 neither.
After splitting: full27 train/4 validation; repair28 train/6 validation;
512 training anchors and58 validation anchors. Rejections include1,456
unverified/unfinished attempts and260 longer than16,384 tokens. All three arms
correctly report `adequately_populated:false`.

Uniform sees only10 hard updates out of216 (4.63%). Its `hard_unique=27` is
**available pool size**, not27 distinct hard problems actually visited: at most
10 were visited. Balanced sees108/216 hard updates; repair112/224, both50%.
Those are full-run exposures, while the latter two export best step192 (96
hard visits in their alternating schedules). Selection has only4/6 hard-val
IDs and improves macro CE by less than0.3%; repeated exposure cannot substitute
for a large, varied verified failure population. No adequately powered test of
failure learning or preference/RL has been completed by these results.

### Physical accounting and submissions

| A artifact | Raw disk bytes | SHA256 prefix |
|---|---:|---|
| repeat KD |900,749,367|5a6237a51e18|
| diverse KD |900,750,003|d7770aa65617|
| hidden KD |900,749,367|4c13c0f1d62a|
| block QAT |900,750,647|3bd90ed977f3|
| diverse solution CE |900,752,547|4c615ff1e0c0|

All use900,534,656 tensor bytes; exact hashes/parent/data contracts are in the
unchanged evidence. All fit R40's **historical research** A931,982,809-byte
ceiling, but exceed the conservative current TA864,000,000-byte ceiling **in
this raw form**. R39's lossless Week5 packaging reduced900.75MB to847.37MB,
so exact lossless re-encoding is a promising next measurement, not already
measured eligibility for these changed centroids/codes.

Each new B base-plus-adapter totals1,857,143,781 charged bytes: base
1,802,225,536, keep IDs205,019, adapter54,713,226. It fits historical
B1,863,965,619, but is129,143,781 over conservative TA1,728,000,000. No complete
new lossless package is measured. Do not silently rank these as TA20% eligible.
Week5 R39 long-KD and protect-down packages remain unchanged and verified;
Google Form submission is still not confirmed in this conversation.

### Next decisions, not another round built here

1. Physically lossless-package CE and hidden, then measure complete TA bytes;
   audit retained x_gdn/R34 packages too. Preserve exact decoded BF16 weights.
2. Give plain diverse KD the missing same-audit diagnostic. Any further use of
   this audit is now exposed, not fresh confirmation. Test the A nominees on
   an independently frozen, question-quality-audited source and full-vocabulary
   TA policy, with a matched BF16 reference before claiming broader transfer.
3. Next research should target verified solution diversity/constraint fidelity
   in learned A representations. For B, acquire a meaningfully larger diverse
   hard population before more rank/sampler tuning. Keep training failures and
   all audit questions separate; never train on these inspected audit examples.

See the [R1–40 global retrospective](../../../docs/research/POST-R40-GLOBAL-RETROSPECTIVE.md).

## Historical construction and live repair notes

The following was written before final evidence arrived. Resume instructions
describe the resolved incident, not a request to rerun the completed suite.

Historical status: **running; block-QAT OOM repaired — 13 September 2026**. Follows the
[R39 response-level review](../r39_horizon_residual/FAILURE-REVIEW.md).
Eight planned training arms: five A and three B, plus retained references.
**78 stages; up to49 evaluation invocations /12,640 responses**, including
repeated populations and seeds, not12,640 independent questions. A B arm with
fewer than8 distinct hard training or2 validation IDs is explicitly untrained.
There is no new result, submission or automatic narrative checkpoint.

## Live execution repair

The supplied Pandu log completed7/78 stages: setup, data, both B restores,
A repeat-KD, diverse-KD and hidden-KD. Only `train_a_block_qat` failed, in
`nearest` while allocating a180MiB int64 assignment buffer on a47.37GiB GPU.
The process already occupied47.32GiB; this was a capacity failure, not evidence
of another user's process. Independent hidden-KD finished and was marked done.

The repair bounds nearest-center scratch to chunks of independent groups,
preserving exact elementwise comparisons and first-center ties. Block-QAT also
keeps unused vision towers on CPU and offloads autograd-saved tensors to CPU.
No8k context reduction, precision change, altered optimizer or changed loss.
Unit tests compare old/new assignments and exact QAT gradients; the native
Qwen smoke includes non-reentrant checkpointing plus saved-tensor CPU hooks.
This is not a full4B CUDA capacity certificate; Pandu must verify the headroom.

Rerun the same runner after pulling. Completed stages remain skipped; failed
QAT resumes its last complete64-step checkpoint, or starts that arm if none
was saved. Do not delete `.work/r40`, artifacts or optimizer files. Week5
preparation is a separate CPU-only operation and does not replace `eai`.

## Why this round changes the research premise

R39 A gains+17/+21 paired numeric-audit answers, but wrong finished responses
rise37→72 across seeds. Supplied examples lose inequalities, conflate different
objects and assert unsupported extrema. The larger learned model is now worth
training for reasoning fidelity; another output-limit increase or cold codec
is not motivated. Frozen quantization assignments constrain R39 to moving
shared centroids. R40 opens a bounded global full-weight path in one arm.

B has not tested adequately populated failure learning: matched-pair assembly
left16 hard examples against512 anchors. The standalone full-solution arm did
not logically require a usable repair, yet discarded full-only successes.
R40 reuses the expensive retained teacher attempts and removes that intersection
constraint. No new8-hour blind teacher-retry sweep is scheduled.

Published context: [EfficientQAT](https://aclanthology.org/2025.acl-long.498/)
distinguishes block-wise all-parameter training from end-to-end quantization-
parameter training. [OneBit](https://proceedings.nips.cc/paper_files/paper/2024/file/7a7a3f53faafc0161be0fcb57e5fa078-Paper-Conference.pdf)
uses quantization-aware distillation for extreme low-bit representations.
These support learned low-bit recovery, not a claim that our hybrid Qwen model
matches their reported results. R40's rotating native-layer latent updates use
the **whole-model output loss**, unlike independent local reconstruction.
This is a new project experiment with known ingredients, not an established
new algorithm or a faithful reproduction of either paper.

## A /10%: five physical candidates

Every arm starts at the R39 long-KD artifact,900,750,143 bytes. No uncharged
residuals. Same2,048 global updates,8,192 context cap,256 selected completion
positions, BF16 simulated codebooks, AdamW centroid lr1e-5 and unchanged output
vocabulary. Common fresh validation128; select lowest KL+0.5 complete-target
CE at step0/512/1024/1536/2048. Report KL and CE separately. This selector is
a training heuristic, not proof of best free-running math.

| Arm | What changes | Question answered |
|---|---|---|
| `repeat_kd` | Existing512 A training problems, repeated at matched2,048 updates | Is more training alone enough? |
| `diverse_kd` |2,048 newly selected verified DeepMath problems | Does source diversity beat repeated optimization? |
| `hidden_kd` | Same new data; KL +0.1 cosine loss on normalized final decoder states at the same selected positions | Does richer teacher representation supervision help beyond logits? |
| `block_qat` | Same new data; rotate a native layer's latent full weights through64 global updates while all centroids learn | Can changing stored assignments improve what fixed-codebook learning cannot? |
| `diverse_answer` | Same new data; KL +0.5 CE only on complete verified solutions | Does the earlier CE trade-off improve with fresh data rather than repeated epochs? |

The assignment arm starts each latent master at the current decoded weights,
so opening the block preserves its BF16 output. It uses AdamW master lr1e-4,
gradient norm clipping1, commits actual nearest-code assignments after64 updates,
and rotates through all32 native text layers once over2,048 steps. Other layers'
assignments stay fixed during each block; their centroids remain globally
trainable. Only one layer's masters/optimizer occupy extra GPU memory. The
existing latent QAT operator scales active centroid gradients by1/sqrt(group);
this combined recipe is not an isolated assignment-only ablation. Master
optimizer state resets at each block; checkpoints are committed at boundaries.
It is not simultaneous whole-model full-precision-master QAT.

Evidence reports each active projection's assignment-change fraction. A zero
change is visible, not advertised as successful code learning. Exact BF16
decompression uses the existing learned-centroid artifact decoder; no deployment
architecture change. Added training state is not part of the submitted model;
all exported weights/codebooks/codes remain physically charged under931,982,809
bytes. Best-step export can legitimately select step0 and must disclose it.

Hidden-state KD uses final decoder normalization **outside** checkpointed layer
regions. Native backward testing caught and fixed a recomputation mismatch from
an earlier layer-hook implementation. The finished implementation passes the
checkpointed gradient/export smoke. This is not a proof that it preserves
mathematical constraints, and inference has no extra constraint prompt.

## B /20%: use independent populations and measure hard-data exposure

All begin from x_gdn with identical FP32 rank8 adapters: lr1e-5, alpha8,
dropout0, MLP/GDN projections, no full-attention adapters. Full representation
includes base, vocabulary and adapter/config bytes under1,863,965,619 bytes.

| Arm | Hard-example pool | Sampling |
|---|---|---|
| `full_uniform` | Every eligible distinct full teacher solution, whether or not a repair exists | Uniform over hard examples plus up to512 anchors |
| `full_balanced` | Exactly the same full pool, IDs and split |50% hard /50% anchor updates |
| `repair_balanced` | Every eligible distinct continued-prefix solution, whether or not a full solution exists |50% hard /50% anchors |

Use existing R38/R39 exact-token attempts, accept only unchanged-verifier-correct
finished trajectories, select shortest eligible per problem/type. Keep failed
prefixes verbatim and never supervise their incorrect tokens. Complete sequence
cap remains16,384; no spliced context or artificial EOS. Report overlength and
too-few-label rejections separately, as well as full-only/repair-only/both/neither.
Longer full-context recovery remains **unexplored**, not claimed exhausted.

Per-problem SHA split prevents full/repair variants or anchor IDs crossing train
and validation. Hard and anchor validation losses are printed separately and
equally weighted for checkpoint selection, including step0. Sampling is the
only difference between the two full arms. Training budget is min(2,048,
8×hard-training-count) updates: matched for those full arms, with at most4 hard
passes in balanced sampling. Report unique hard IDs and actual hard updates.
This prevents a small hard pool from masquerading as large-scale training.
Repair versus full is now a population+supervision comparison, **not matched
causal proof of prefix intervention**. Below128 hard training IDs remains
explicitly exploratory even when the arm runs.

## Data, evaluation and selection

Pinned R38 DeepMath revision; lexical near-duplicate exclusion against historical
data and within this new selection. Freeze300 fresh numeric-answer difficulty
6.5–8.5 questions **before** selecting2,048 training and128 validation problems
from the remaining difficulty5.5–8.5 pool. Solutions are training-only; the audit
JSONL contains no solutions. New training uses final-answer-verified source traces.
Lexical exclusion is not semantic or pretraining decontamination, and verified
answers do not certify every reasoning step. Numeric gold does not certify a
single-part well-posed problem; preserve frozen scores and inspect examples.

Fresh audit is **DeepMath, not R39 Omni**. Compare only same-run controls. Main560,
gate100 and Omni dev100 are exposed diagnostics, not new held-outs. Do not train
on the supplied R39 failure examples. Planned evaluations:

- Every A arm plus R39 long-KD parent: gate100 and dev100 unconditionally after
  physical size acceptance. Nominate top2 by equal gate+dev accuracy sum, dev
  tie-break, before fresh audit.
- Every enabled B arm plus x_gdn and the R39 full-solution adapter: gate100,
  dev100 and main560. Nominate top2 new arms by dev then main, before audit.
- Fresh audit300, seeds4010/4020: A parent, both new nominees, **R39 short-KD
  and answer-CE controls**. This finally checks the older horizon/CE trade-offs
  on a shared new population rather than declaring a gate-only mechanism.
- Same fresh audit/two seeds for B x_gdn, prior R39 full and both nominees;
  these four also get Qwen-policy main560.

All primary runs: temperature1, thinking on,32,768 output tokens per question,
top-p1, top-k−1, presence0, repetition1. Secondary Qwen policy comes unchanged
from the existing policy registry. No best-of-N, rescoring or test-time voting.
Two seeds share the same300 questions; cluster paired analysis by question.
Two nominees mean multiple comparisons: disclose all outcomes and adjust any
formal family-level significance claim. No automatic winner/weekly submission.

Final evidence includes learning curves, assignment changes, acquired unique
populations, physical bytes, wrong-finished versus wrong-truncated counts,
paired IDs, correctness/termination transitions, and **paired response excerpts
for both wins and losses**. Per-category random excerpt sampling is deterministic;
it remains stratified, not a whole-population prevalence estimate.

## Run on Pandu

Planning budget: **roughly2–3 days on two RTX6000 Ada48GB GPUs**, potentially
longer for slow full-model backward or many32k completions. This is an estimate,
not a measured R40 duration. CPU data selection/restores can leave GPUs idle;
generation shards use all supplied GPUs,92% vLLM memory and up to32 sequences
per worker. Training runs one candidate per GPU in waves; it is not tensor
parallel training. One, two, three or more unique physical GPU IDs are accepted.
Terminal stage updates plus30-minute active-worker heartbeats; detailed training
logs carry64/128-step diagnostics. A stage count is not an elapsed-time fraction.

```bash
cd ~/projects/eai-math-kislay
git pull --ff-only
conda activate eai
unset CUDA_VISIBLE_DEVICES
./scripts/setup_round40.sh
./scripts/run_round40.sh 2,3 data/traces.jsonl
```

To resume after interruption, rerun the same runner command. Completed stages,
complete generation shards and saved optimizer boundaries are reused. Changing
GPU count is supported; incomplete evaluations may recompute under new sharding.
No automatic package upgrades, new environment, broad cleanup or blind retries.
Failures are printed immediately; independent active workers may finish before
the runner exits nonzero. Do not start simultaneous R40 runners.

Need180GB temporary free disk for restores/training state. On successful
completion only R40 `restores/` and `learning/` intermediates are deleted;
physical candidates, adapters, datasets and all evidence remain. Use
`--keep-restores` to keep both intermediate trees instead. Nothing from older
rounds is deleted. Do not clean retained R39 A variants, full adapter, x_gdn,
BF16 source or teacher-attempt archives before this run.

After completion:

```bash
python scripts/181_collect_round40.py
```

Attach `runtime/final-evidence.txt`, `runtime/evidence.json` and
`runtime/failure-examples.json` from this round. No narrative checkpoint until
the user decides the results warrant one.

## Local verification boundary

CPU unit tests cover independent acquisition, leakage-free ID splits, equal
step budgets, latent-weight opening/export and the entire78-stage runner graph
with both enabled and deliberately skipped B arms. Native tiny Qwen3.5 under
Transformers5.14.1 passes hidden-KD checkpointed backward, nonzero master and
centroid gradients, changed assignments and exact BF16 export. No downloaded
4B CUDA training, actual server data yield or vLLM quality result is claimed
before Pandu runs the suite. Existing eai package versions stay unchanged.
