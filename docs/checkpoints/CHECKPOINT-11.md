# Checkpoint 11 — Round 29 physical representation frontier

Date: 25 August 2026

Scope: exact physical promotion of the four Round-28 breadth premises plus one
adaptive-sparsity control, repeated Bucket-B measurement, and lossless codec
audit

Model: `Qwen/Qwen3.5-4B`

## Outcome

Round 29 completed 78/78 stages in 12h58m on one RTX 6000 Ada. It built eight
charged physical representations, restored all seven that fit the historical
1,682,400,000-byte Bucket-B ceiling, evaluated them through a frozen
n=30→repeated-n=100→repeated-n=560 funnel, and round-tripped the full R13 byte
stream through a compiled tile-rANS codec. No stage failed and the final
diagnostics were empty.

No model advances the Bucket-B frontier. ASTC-20 is the closest candidate, but
the same-invocation repeated checkpoint leaves R13 ahead by two answers and
healthier on both parse and termination. The result is near-neutral evidence
for a new decoder algebra, not a model win.

## Authoritative repeated checkpoint

| model | replicate A | replicate B | pooled correct | pooled accuracy | parse | truncation |
|---|---:|---:|---:|---:|---:|---:|
| R13 physical control | .8625 | .8661 | **968/1120** | **.8643** | **.9536** | **.0563** |
| ASTC-20 | .8571 | .8679 | 966/1120 | .8625 | .9509 | .0661 |
| width 7296 | .8250 | .8143 | 918/1120 | .8196 | .8893 | .1214 |

The collector's frozen `n560` selection names ASTC-20 because it ranks only
new candidates. It is not the project winner. No paired-row flips were pasted,
so this checkpoint makes no significance claim; none is needed to reject a
candidate with a lower point estimate and worse termination than its matched
control.

R13 also spans `.900→.810` across its two n=100 runs before converging to a
much tighter `.8625→.8661` at n=560. This repeats the Round-28 lesson: n=30 and
n=100 are coherence and elimination screens, not instruments for selecting
one- or two-point gains.

## Physical representation audit

| candidate | bytes | B margin | changed MLP tensors | mean tensor RMSE | decisive result |
|---|---:|---:|---:|---:|---|
| ASTC-20 | 1,652,903,828 | 29,496,172 | 15 | .002011 | 966/1120; near-neutral, not better |
| ASTC-50 | 1,695,302,838 | -12,902,838 | 39 | .001775 | rejected before restore/eval |
| SLiM rank 8 | 1,549,237,017 | 133,162,983 | 96 | .003542 | 1/30, parse .100 |
| SLiM rank 32 | 1,599,555,221 | 82,844,779 | 96 | .003512 | 0/30, parse .200 |
| PATCH rank 8 | 1,570,227,167 | 112,172,833 | 96 | .003242 | 1/30, parse .133 |
| PATCH rank 32 | 1,620,577,469 | 61,822,531 | 96 | .003214 | 6/30, parse .300 |
| width 7296 | 1,593,702,666 | 88,697,334 | 96 | .004374 | 918/1120; coherent but -4.46 points |
| width 6912 | 1,552,451,748 | 129,948,252 | 96 | .004766 | n=100 mean .810; stronger removal is worse |

The size ordering and quality ordering are almost unrelated. The two SLiM
artifacts are the smallest local-RMSE candidates yet destroy generation. The
width candidate has the largest reported RMSE of the tested valid artifacts
but remains a functioning model. Local weight/tensor reconstruction is again
insufficient for selecting compressed reasoners.

### ASTC-like block coding

ASTC-20 replaces 15 selected MLP tensors with exact project-native 128-bit
blocks and adds 26,422,038 bytes relative to R13. It loses only two answers
over 1,120 repeated problems, showing that coupled endpoint/index coding can
be nearly behavior-preserving. It nevertheless increases truncations from
63 to 74 and does not beat the control.

ASTC-50 has lower mean tensor RMSE but exceeds the conservative ceiling by
12.90 MB. A future exact-ceiling ASTC endpoint is technically possible, but
Round 29 gives no evidence that a budget interpolation will improve accuracy;
it must not become an open-ended budget sweep.

The separate 65k ASTC arm scores `.400`, parse `.767`, truncation `.283`, and
31,292 mean tokens on 60 hard problems. Without a matched R13 65k arm this is a
fragility diagnostic, not a causal ASTC penalty.

### Structured sparsity and recovery

Whole-MLP 2:4 W4 plus rank-8/rank-32 correction fails the n=30 coherence gate.
The PATCH-style 20%-dense/80%-sparse allocation is directionally better at rank
32, reaching 6/30 instead of 1/30, but remains far below a viable model. More
rank slightly lowers tensor RMSE in both families without rescuing language
behavior. Close rank, seed, and minor tile-fraction sweeps of these exact
project-native formulations. This does not claim that every canonical SLiM or
PATCH training recipe is invalid; it rejects the tested post-hoc physical port.

### Coupled SwiGLU width removal

Coupled pruning is the only new representation that remains coherent across
the full checkpoint. Width 7296 frees 88.70 MB but loses 50/1120 answers and
roughly doubles truncation. Width 6912 is already worse at the repeated n=100
tier. Width-only selection is closed.

This branch earns one changed-premise continuation because it supplies a
healthy structured subnet and real byte budget. Round 28's promotion contract
explicitly called for **prune→distill→W4**; Round 29 measured prune→W4 but did
not distill the subnet. The next legitimate depth experiment is behavioral
distillation/recovery of the 7296-wide structure under exact byte charging,
not a finer width grid.

## Exact lossless codec

The compiled 1 MiB-tile order-0 rANS stream decodes byte-identically:

- serialized raw bytes: 1,790,918,850;
- tiles: 1,708;
- decoded SHA-256 equals raw SHA-256;
- tile-rANS artifact: 1,627,506,928 bytes;
- source whole-file zlib artifact: 1,626,481,790 bytes;
- rANS delta: **+1,025,138 bytes**, or 0.0630% larger.

The exactness and independent-tile infrastructure pass; the storage premise
does not. Close this order-0 format as a zlib replacement. A return requires a
new context model or separation by code-stream semantics, not different tile
sizes alone.

## Frozen state

| bucket | retained reference | checkpoint conclusion |
|---|---|---|
| A / 10% | none | unchanged; known local/PTQ candidates remain zero-correct |
| B / 20% | R13, 1,626,481,790 bytes | robust control; Round-29 repeated `.8643` |
| C / 40% | R18 physical artifact | unchanged; `.916` on the Round-27 reset |

## Operational notes

The invocation supplied only physical GPU `1`, so one GPU was used exactly as
requested; this was not a runner-side utilization cap. vLLM retained the
intended `0.92` memory-utilization setting. Despite the manifest's initial
303-hour estimate, the round finished in 12h58m because its static weights
included every conditional branch and did not recalibrate after size/coherence
rejections. Future progress manifests should distinguish maximum possible work
from the active frozen funnel and update ETA when branches are skipped.

Before the run, Pandu's untracked Round-28 archive was moved to
`~/eai-pull-backups/r28/archived-summary.pandu.json`; `cmp` reported that it is
not byte-identical to the tracked canonical archive. This did not affect Round
29's immutable-source audit or evaluation. Keep the backup until its semantic
diff is reviewed; Checkpoint 10 and the tracked archive remain the declared
Round-28 source of truth.

Retain `archived-summary.json`, selections, compact reports, and any source
representation required to reproduce the R13 control. All Round-29 candidate
artifacts and expanded restores are reproducible non-winners and may be
deleted after this freeze. The 7296 channel-selection metadata is worth
retaining only if the next round performs the earned distillation experiment.

Detailed evidence: `../../experiments/rounds/r29_physical_frontier/ROUND.md`.
