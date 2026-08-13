# Round 14 — local allocation, B reinvestment, learned sub-2-bit A

**Status:** complete — all 12 quality arms collected

**Command:** `./scripts/run_round14.sh 2,3 data/traces.jsonl`

**Expected duration:** roughly 80–220 hours. GSQ is the dominant and most
variable phase; every completed layer is resumable.

## Final result

Round 14 established a new Bucket-C frontier. The 64-row activation allocator
scored **0.929 at n=560** (parse .961, truncation .046) in 3,349,966,080
charged bytes. It improves roughly three to four problems over Round 13's per-tensor .923 while
remaining only 33,920 bytes below the 3.35 GB experimental budget. Refining to
16 rows scored .925 and refining to 4 rows scored .921. Local allocation is
therefore validated, but the monotone decline below 64 rows says that the
32-trace sensitivity estimate may become too noisy or fragmented at very fine
granularity. Block 64, not the finest selector, is the measured operating point.
The +.006 over Round 13 is an empirical frontier, not yet a statistical claim:
paired flips or a repeat sensitivity seed should confirm the three-to-four-problem gain.

Bucket B did not move. The best Round-14 row was the W9 attention artifact at
**.868**, below Round 13's W8 .879 frontier despite consuming 1,680,340,381
physical bytes. The 60k-W4 and 160k-W2 asymmetric-input rows scored .866 and
.855. The 100k-W3, W10, and W11 streams exceeded the conservative ceiling and
were correctly rejected before generation. Entropy coding remains a useful
enabler, but both obvious ways of reinvesting its remaining capacity—more input
rows and more full-attention bits—are now empirically exhausted.

GSQ made one diagnostic improvement without producing a Bucket-A candidate.
The learned four-level 2-bit control parsed 7/12 and truncated 8/12, substantially
more coherent than the cold 2-bit controls, but answered 0/12 and projected to
1,035,007,552 bytes, 195,007,552 over A. In-band learned ternary and binary
bodies both scored 0/12 with zero parse and full truncation. This closes local
layer-output reconstruction as the objective for A; it does not close global
reasoning-aware distillation or an exact mixed 1/2-bit representation.

## Final evidence

| candidate | band | bytes | n | accuracy | parse | truncation | mean tokens | acc\|finished |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `short_c_block64_activation` | C | 3,349,966,080 | 560 | **.929** | .961 | .046 | 7,622 | .972 |
| `short_c_block16_activation` | C | 3,349,992,448 | 560 | .925 | .961 | .046 | 7,551 | .968 |
| `short_c_block4_activation` | C | 3,349,999,616 | 560 | .921 | .954 | .048 | 7,363 | .968 |
| `short_b_m3l4a8e8_i60e4_token_zlib` | B | 1,659,732,029 | 560 | .866 | .943 | .054 | 8,276 | .913 |
| `short_b_m3l4a8e8_i100e3_token_zlib` | B | 1,688,249,496 | — | size rejected | — | — | — | — |
| `short_b_m3l4a8e8_i160e2_token_zlib` | B | 1,668,090,592 | 560 | .855 | .907 | .087 | 9,024 | .935 |
| `short_b_m3l4a9e8_body_token_zlib` | B | 1,680,340,381 | 560 | .868 | .963 | .043 | 7,592 | .907 |
| `short_b_m3l4a10e8_body_token_zlib` | B | 1,716,200,619 | — | size rejected | — | — | — | — |
| `short_b_m3l4a11e8_body_token_zlib` | B | 1,753,661,569 | — | size rejected | — | — | — | — |
| `gsq_2bit_a` | control | 1,035,007,552 | 12 | .000 | .583 | .667 | 22,523 | .000 |
| `gsq_ternary_a` | A | 828,896,832 | 12 | .000 | .000 | 1.000 | 32,768 | — |
| `gsq_binary_a` | A | 589,362,752 | 12 | .000 | .000 | 1.000 | 32,768 | — |

The three successful B streams saved 170,933,198, 211,775,275, and
147,302,963 bytes respectively relative to their raw artifacts. The three C
selector streams cost 17,664, 70,656, and 282,624 bytes. Diagnostics reported
no residual errors.

## Decision from Round 13

Round 13 moved C to .923 and B to .879, while closing the remaining
training-free Bucket-A branches. Round 14 therefore combines depth and breadth:

- C refines the winning short-source activation allocator from whole tensors to
  output-row blocks.
- B spends measured entropy headroom on either input vocabulary or fragile full
  attention and measures the exact physical boundary.
- A stops tuning cold ternary projections and trains the discrete weights with
  GSQ/Reasoning-QAT.

There are **12 quality arms**: three C, six B, and three A (one 2-bit
out-of-band control plus ternary and binary Bucket-A representations).

## Phase 0 — reproducible source and sensitivity

The runner recreates Round 13's short2500 source and captures 32 train-only
activation traces. Construction uses the first requested GPU. Evaluation is
sharded over every requested GPU.

## Phase 1 — Bucket C block allocation

The three arms use row blocks 64, 16, and 4. Within each block, the allocator
chooses MLP 4/5/6/8, GDN 5/6/8, or full-attention 8/12/16 bits under an exact
3.35 GB budget. It charges one physical selector byte per adaptive block.
Comparing the three granularities tests whether Round 13's per-tensor optimum
was hiding small high-sensitivity subspaces.

C follows n=30 -> n=100 -> n=560. Only candidates matching the .923 frontier
retain their expanded checkpoint.

## Phase 2 — Bucket B entropy reinvestment

Every arm inherits short2500, GPTQ-GAR W3 MLP/W4 GDN, a 30k output vocabulary,
the token-string predictor, and real zlib storage.

| family | arms | question |
|---|---:|---|
| asymmetric input | 60k-W4, 100k-W3, 160k-W2 | how far does more exact prompt vocabulary help once the body is W3/W4/W8? |
| attention boundary | W9, W10, W11 full attention | how much precision can the 55.9 MB measured margin buy before the physical ceiling? |

The packer now round-trips widths above eight bits without narrowing codes to
uint8. Every artifact is measured after compression; over-ceiling candidates
are recorded as size rejects without generation. B follows n=30 -> 100 -> 560
and retains only candidates matching .879.

## Phase 3 — learned Bucket A

GSQ is pinned at commit `03fc16484c369e3127225615d5e03e8d3a6043e3`.
The project does **not** install GSQ's Torch/vLLM environment. Setup adds only
`lion-pytorch==0.2.3`, verifies the core package snapshot is unchanged, applies
a small Qwen3.5/current-compressed-tensors adapter, and uses a no-op WandB shim.

The three arms train all MLP, GDN-major, and full-attention linear weights:

| arm | learned levels | role |
|---|---|---|
| `gsq_2bit_a` | four | cold-start control; may exceed A |
| `gsq_ternary_a` | {-1, 0, +1}, group 256 | primary in-band candidate; larger groups keep charged scales below A |
| `gsq_binary_a` | {-1, +1} | maximum compression/control |

Training uses 128 train chunks, 16 validation chunks, and 128 GPTQ calibration
chunks of length 1024 from verified traces. A one-layer smoke precedes each full
run; the same run then resumes through all 32 layers. The exporter reconstructs
an ordinary BF16 multimodal checkpoint, fits the established 30k vocabulary
predictor, and reports an auditable representation: repacked code bytes plus
exact GSQ scales, protected tensors, and vocabulary side information.

A retains the strict n=12 coherence gate before n=30 -> 100 -> 560. A failed
candidate's expanded checkpoint and GSQ layer shards are removed.

## Storage and recovery

- `.round14/<candidate>.done` and GSQ `progress.json` files make the round safe
  to restart with the same command.
- The runner recommends 120 GB free because one expanded model, one physical B
  artifact, and one GSQ layer run coexist temporarily.
- Failed C/A models, B restores, and sub-frontier artifacts are deleted.
- Three GPUs are valid, but GSQ construction remains single-GPU; additional
  GPUs accelerate only sharded evaluation.

## What to paste

The runner prints the evidence block. It can be regenerated without rerunning:

```bash
python scripts/35_collect_round14.py
```
