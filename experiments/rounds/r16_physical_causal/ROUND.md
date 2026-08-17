# Round 16 — physical-first scale coding and causal Bucket-B isolation

**Status:** complete — all six candidates reached n=560 in 6h36m

**Command:** `./scripts/run_round16.sh 2,3 data/traces.jsonl`

**Scale:** two physical Bucket-C artifacts, two unchanged physical Bucket-B
calibration controls, one pre-GPTQ adaptation diagnostic, and one physical
adapted-B artifact. Every promoted candidate reaches n=560.

## Final result

Round 16 converts the replicated block-64 result into the new **physical C
frontier: .932 at 3,350,409,198 bytes**. Ordinary FP16 scales score two points
above the Week-1 physical artifact and one problem above the Round-15 expanded
proxy. Physical packing is therefore not intrinsically responsible for the
earlier `.929 expanded -> .914 physical` gap; the saved allocation/source and
run interaction was. The raw artifact now replaces every expanded proxy in
frontier claims.

Power-of-two scale normalization scores `.923` at the same tensor bytes. Raw
wins 16 paired examples and normalized wins 11 (exact McNemar p=.442). The
difference is not statistically decisive, but normalization has no upside: it
does not reduce the reported maximum scale-storage error, makes five fewer net
predictions correct, and slightly increases truncation. Close this exact
same-byte normalization premise and keep raw scales.

The Bucket-B causal matrix rejects calibration seed as the Round-15 failure.
The unchanged rebuilt source scores `.857` at seed 0 and `.870` at seed 1505;
the 29/36 paired flips are compatible with noise (p=.457). Neither rebuild
reproduces the retained Round-13 `.879` artifact, showing that independently
recreating the short2500 training pipeline did not recreate the exact learned
source. The historical physical artifact remains the only canonical B base.

Hard-target adaptation reaches `.879` before GPTQ but falls to `.841` after
seed-0 GPTQ. Its paired loss is 42 BF16-only versus 21 physical-only examples
(p=.011). Re-quantization, not seed 1505, destroys useful adapter changes. Do
not repeat merge-then-GPTQ recovery. A future B training branch must either
optimize through the quantizer or store a physically charged correction stream
without reprojecting it onto the old code grid.

| candidate | role | bytes | accuracy | parse | truncation | mean tokens |
|---|---|---:|---:|---:|---:|---:|
| `c_physical_raw_seed1501` | physical C | 3,350,409,198 | **.932** | .950 | .050 | 7,543 |
| `c_physical_pow2_seed1501` | physical C | 3,350,410,253 | .923 | .950 | .055 | 7,617 |
| `b_base_seed0` | physical B control | 1,626,470,423 | .857 | .934 | .064 | 8,185 |
| `b_base_seed1505` | physical B control | 1,626,480,493 | .870 | .952 | .052 | 7,824 |
| `b_adapt_uniform_bf16` | uncompressed diagnostic | — | .879 | .950 | .064 | 8,419 |
| `b_adapt_uniform_seed0` | physical B | 1,629,746,101 | .841 | .921 | .093 | 8,646 |

There were no critical errors. Every GPTQ capture had exact-code error zero;
the `fallback` hits were serialized fields and untied-weight warnings were
non-fatal.

## Decisions

1. Adopt `c_physical_raw_seed1501` as the only current C frontier.
2. Reject power-of-two scale normalization under this codec.
3. Retain the Round-13 `.879` B artifact; recreated sources are controls, not
   replacements.
4. Close hard-target LoRA followed by re-GPTQ. The paired post-GPTQ loss is the
   only statistically clear causal change in this round.
5. Reinvest C's real file headroom and test output-gradient/Fisher allocation
   next; this changes both the physical capacity and the importance signal.

## Why this is globally directed rather than locally optimized

Rounds 1–15 have already covered the major compression axes:

| axis | tested evidence | current decision |
|---|---|---|
| decoding | penalties, sampling, token budgets | rp=1.20 fixed; decoding cannot rescue collapsed weights |
| scalar PTQ | RTN, GPTQ, groups, mixed components | calibrated GPTQ is essential below four bits |
| structural compression | sharing, low-rank deltas, pruning constraints | untrained/unaligned variants closed |
| extreme low bit | binary, ternary, sparse residual, VQ, GSQ | local/cold A objectives closed; global distillation remains distinct |
| transforms/symmetries | Hadamard, gauge, sigma-delta, SRR | closed under their tested premises |
| source learning | short2500, balanced6000, recovery LoRA | short2500 adopted; hard-target recovery did not improve B |
| storage | vocabulary omission, prediction, zlib | prediction and exact entropy coding adopted |
| allocation | per-tensor and block-local rate–distortion | block64 reproduced at .930/.927 expanded |

The recent emphasis on B/C is deliberate, not accidental local search: those
are the only bands with nonzero submission candidates, while every A object is
still 0/12. Round 16 nevertheless contains both **depth** and **breadth**:

- depth: resolve the expanded/physical C discrepancy and the confounded B
  adaptation result;
- breadth: test a new same-byte block-floating representation for group scales,
  borrowed from signal processing rather than another allocation tweak.

No result is selected by reconstruction error alone. Physical artifact bytes
and generation remain the decision criteria.

## Discovery that changes the C experiment

The expanded C allocator computes each group scale in FP32, applies the grid,
and saves the resulting weights as BF16. The physical codec stores the scale
itself in FP16 and reconstructs from that rounded scale. Week 1 allowed a
maximum per-weight mismatch of .0185546875 and then measured .914 physically
versus .929 expanded. A small local tolerance is therefore not a sufficient
end-to-end equivalence criterion for billions of weights and long recurrence.

Round 16 evaluates only models restored from their actual compressed artifact.
There is no separate expanded selection score. Both C arms reuse the replicated
seed-1501 block-64 allocation and have exactly the same tensor payload bytes:

| candidate | scale stream | new idea |
|---|---|---|
| `c_physical_raw_seed1501` | ordinary FP16 group scales | direct physical control |
| `c_physical_pow2_seed1501` | FP16 scales normalized by one exact power-of-two exponent per packed entry | block-floating scale protection at unchanged tensor bytes |

Power-of-two normalization moves small 9–12-bit scales out of FP16's subnormal
range. The multiplier/divisor is exact, and only a small integer per tensor
entry is added to file metadata. Codes, number of FP16 scales, selectors, and
charged tensor bytes are unchanged. The packer reports scale-storage error
against the ideal FP32-scale grid separately from ordinary quantization error.

Promotion requires:

1. 3,349,982,464 tensor bytes and both tensor/file size below 3.36 GB;
2. format, row-block, and scale-mode validation;
3. evaluation of the restored physical model at n=30 → 100 → 560;
4. paired flips between raw and normalized physical artifacts.

If normalization recovers the expanded score, it becomes the Week-2 C path. If
both physical arms remain near .914, the `.930` expanded score is retired as a
non-physical research proxy and future allocation is trained/evaluated on the
physical scale grid from the start.

## Bucket-B causal matrix

Round 15 changed two variables together: hard-target adaptation and the GPTQ
calibration seed. Round 16 reconstructs the original Round-13 source pipeline
and changes one variable at a time.

| candidate | source | GPTQ seed | physical? | question |
|---|---|---:|---|---|
| `b_base_seed0` | short2500 + matched W8 attention/embed | 0 | yes | can the R13 `.879` pipeline reproduce? |
| `b_base_seed1505` | identical | 1505 | yes | how much did calibration selection cause? |
| `b_adapt_uniform_bf16` | restored `.879` artifact + uniform hard-target recovery | — | diagnostic | did adaptation help before requantization? |
| `b_adapt_uniform_seed0` | the same adapted source | 0 | yes | what survives when calibration seed is controlled? |

The diagnostic uses the same 30k output mask but is not a Bucket-B artifact.
The other three paths are physically packed, restored, size checked, and then
evaluated. GPTQ seed is now written into both its experiment configuration and
physical artifact report.

Interpretation is precommitted:

- seed 0 reproduces and seed 1505 regresses: calibration-set variance caused a
  substantial part of Round 15;
- adapted BF16 regresses: close the short hard-target training objective;
- adapted BF16 improves but adapted physical regresses: implement projected or
  fake-quant soft teacher distillation;
- adapted seed-0 physical improves: deepen adaptation with the controlled seed;
- seed 0 itself fails to reproduce: first diagnose pipeline/source drift, not
  the training objective.

## Progress and resumption (historical)

`scripts/49_round_progress.py` maintained 28 weighted stages in
`.work/r16/progress.json`. During long commands the runner printed a heartbeat
once per minute. That was useful but too noisy; Round 17 changes the default to
once per ten minutes while retaining milestone updates and on-demand status.

```text
[R16 PROGRESS]  42.7% | 13/28 stages | elapsed 38h 12m | ETA ~51h 06m
  active: unchanged seed-1505 B checkpoint evaluation (2h 17m)
```

Percent is weighted by expected runtime rather than treating a five-minute
preflight like an n=560 evaluation. ETA begins from the manifest estimate and
calibrates only after at least 15 minutes of completed observed work. Completed
and skipped stages persist across reruns.

Show progress from another terminal with:

```bash
python scripts/49_round_progress.py show --state .work/r16/progress.json
```

The pessimistic manifest totaled about 104 hours, while the measured run took
6h36m on Pandu. Round-17 estimates are recalibrated from this observation.

## Storage policy

- Minimum/recommended free disk: 45/75 GB.
- Expanded C checkpoints are never materialized; allocation fallback uses
  `--report-only`.
- Only one B GPTQ/restore intermediate exists per arm.
- B control artifacts are deleted after evidence unless they exceed `.879`.
- The existing R13 physical frontier remains the canonical fallback.
- Compact allocation reports, artifact sidecars, generations, summaries, and
  the best physical C artifact remain.

## What to paste

At completion paste:

```bash
python scripts/50_collect_round16.py
python scripts/49_round_progress.py show --state .work/r16/progress.json
```

The collector includes every deepest tier, physical sizes, scale-storage error,
paired flip counts, progress completion, and diagnostics.
