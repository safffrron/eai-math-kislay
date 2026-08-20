# Checkpoint 7 — rounds 19–22

Date: 21 August 2026

Scope: research checkpoint immediately before the Week-2 submission bake-off

Model: `Qwen/Qwen3.5-4B`

This freezes the factual research record after Checkpoint 6. It does not
include or anticipate the Round-23 weekly selection.

## Frontier at the checkpoint

| bucket | best observed | robust reference | decision |
|---|---:|---:|---|
| A / 10% | no correct in-band candidate | none | paused; all tested local/cold recovery premises remain closed |
| B / 20% | R18 grouped-JSD `.896`, 1,657,231,034 bytes | R13 base `.879`, 1,626,680,806 charged bytes | both enter matched Week-2 bake-off |
| C / 40% | R18 tail-Fisher `.946`, 3,359,426,040 bytes | R16 block64 `.932`, 3,350,409,198 bytes | both enter bake-off; `.946` mechanism did not replicate |

No candidate from rounds 19–22 moved a frontier. The important progress was
closing plausible explanations and separating physical-format success from
generation quality.

## Round 19 — replication and depth

- Independent tail Fisher `.914`, two-seed consensus `.923`, EOS Fisher
  `.927`, and monotonic tail-plus `.923` all fail to reproduce R18 C `.946`.
  Three contrasts significantly lose to R18. The exact artifact remains valid,
  but answer-tail Fisher is not a robust allocation rule.
- Grouped-JSD approximately repeats at `.891` with rank 8. Rank 14 falls to
  `.863`; top100/T1 recovers `.887`; tail-only reaches `.893` while trading
  conditional correctness for termination.
- Lowest training loss is not a valid generation checkpoint selector. Larger
  uniform rank overfits rather than using B's byte margin productively.

## Round 20 — held-out selection and structure

- Six charged B variants score `.864–.886`; none beats R18 `.896`.
- Held-out teacher-loss minima are nearly flat across adjacent training steps
  and do not predict generation accuracy across target structures.
- Top100/T1 fidelity and fixed tail boost fail as primary axes.
- Attention/GDN-only correction gives the best termination (`.039` truncation)
  but only `.880`; MLP-only scores `.864`. This is a structural hint, not a
  candidate.

## Round 21 — frozen grids and adaptive codebooks

- Nearest projection of the learned residual into frozen GPTQ grids scores at
  most `.870`. Even at 4×, MLP changes zero codes and GDN only 103: the useful
  continuous update lies below coarse W3/W4 steps.
- An exact no-change control scores `.843` versus the historical R13 `.879`,
  exposing material generation-run variance.
- Dual W4 adaptive codebooks reduce activation-weighted GDN distortion by
  41.19%, but zlib artifacts exceed B by about 10.2 MB. This opens a physical
  codec question, not an accuracy claim.

## Round 22 — entropy rescue and stochastic realization

- LZMA makes both full adaptive-codebook artifacts legal: activation-aware is
  1,666,741,140 bytes. All five adaptive-codebook arms score `.836–.861` and
  significantly lose to R18 despite 25–43% lower selected local distortion.
  Local reconstruction MSE does not transfer across quantizer families.
- Stochastic projection makes changes in all body components and reaches
  `.891` for seed 2202. The equal-gain seed 2201 scores `.871`, and gain is not
  monotonic with accuracy. An unbiased expected code is not a reliable realized
  model.
- No Round-22 artifact is retained under the predeclared frontier-only rule.

## Technical conclusions

1. B's high-.88/low-.89 regime is credible, but the exact R18 `.896` needs a
   matched operational comparison with the simpler R13 model.
2. C's block-64 mechanism is robust around `.93`; R18 `.946` is best observed
   but the tail allocator is sample-sensitive.
3. Physical accounting is solved for several hard formats—vocabulary IDs,
   adapters, entropy-coded indices, selectors and scales are all charged—but
   better storage is not better semantics.
4. Diagonal activation/Fisher losses rank nearby allocations sometimes, not
   representation changes. Generation is the only promotion metric.
5. Training a continuous correction and projecting afterward is exhausted.
   Any return to B recovery must optimize realized discrete codes directly.
6. A needs a global learned compressed precursor or architecture change; no
   additional cold PTQ, local codebook, sparse residual, or MLP-only repair is
   justified.

The full global accounting is in `TECHNIQUE-RETROSPECTIVE.md`. Across 22 rounds
the search covered decoding, scalar quantization, mixed precision, storage,
vocabulary prediction, learned sources, sensitivity/Fisher allocation,
post-quantization distillation, sharing, sparse/VQ/GSQ representations,
adaptive codebooks, and deterministic/stochastic discrete recovery. The next
research phase must change a failed premise, not tune another local alpha,
rank, seed, or sensitivity sample.

## Retained state entering Round 23

```text
checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz
checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz.keep_ids.json
checkpoints/r18/adapters/b_postq_jsd_r8/
checkpoints/r18/artifacts/c_nested_tail.pt
checkpoints/r16/source/c_seed1501_allocation/block_adaptive_report.json
checkpoints/week01_track1_40_block64.pt
checkpoints/r14_qwen3.5_short2500/
```

R16's physical artifact may be retained or deterministically repacked from its
exact allocation map. All restored BF16 directories are disposable caches.

## Frozen next action

Round 23 evaluates the combined five-contender roster through gate,
checkpoint, and holdout. Per-band selection is written and hashed before any
holdout is opened. After the evidence is pasted, `WEEKLY-CHECKPOINT-2.md` will
record exact winners, artifact hashes, clean reconstruction tests, GitHub/HF
URLs, and the submission receipt.
