# Round 24 — frontier closure

Status: **complete; 31/31 stages; no frontier movement**

Round 24 is the bounded Week-3 closure campaign defined in `../../../docs/planning/WEEK3-PLAN.md`.
It deliberately combines breadth and depth in one resumable long run.

## Fixed roster

| family | target | upstream relationship | changed premise |
|---|---|---|---|
| `twla` | A | pinned TWLA source + project-native E2M port | asymmetric ternary relocation can rescue the symmetric cold start |
| `nanoquant` | A | pinned NanoQuant source + bounded ADMM port | latent binary optimization can beat direct signs |
| `kronq` | B | pinned KronQ source + two-sided K-FAC control | output-gradient curvature matters in addition to activation covariance |
| `trellis` | B | pinned QuIP# source + parity-lattice control | vector geometry/fractional rates beat independent scalar groups |
| `externd` | C | paper-only project-native factor screen | expanded ternary rank can approach ordinary 6-bit quality |
| `recurrent` | A | project-native direct-code STE | GDN trajectory loss can rescue a locally good ternary map |
| `predictive` | B | project-native aligned residual codec | neuron alignment changes the failed layer-sharing premise |

Foreign packages are never installed into the verified environment. Exact
source commits are audited, and a missing Qwen3.5/GDN path is recorded instead
of silently quantizing only Transformer blocks.

## Promotion contract

Every family sees the same captured train-only Qwen3.5 MLP, full-attention and
GDN fields. The report includes weight error, activation MSE, output cosine,
teacher-output JSD, recurrence-drift proxy, and complete projected code bytes.
Thresholds were frozen before the run:

- ordinary families: at least 15% activation-MSE improvement on every required
  component versus the matched-rate control;
- KronQ: the same plus at least 30% mean recurrence-drift improvement;
- recurrent ternary: at least 10% activation improvement and 30% drift
  improvement;
- predictive coding: at least 20% improvement over an unaligned residual;
- every projection must fit its target band.

At most one family per band advances. Selection is written before generation.
Promoted models are expanded faithfully for the n=12/30→100→560 funnel and
compared with same-invocation physical R18 B/C controls.

## Important physical boundary

The new family builders produce faithful BF16 generation diagnostics with
complete code-rate accounting, but they do **not** yet write submission-ready
compact files. Reports therefore say
`projected_only_not_submission_eligible`. A proxy winner must receive a real
writer/restore-equivalence test next round before it can move a physical
frontier. The R18 incumbents remain the only submission-valid artifacts.

## Retention

Keep shared fields, family reports, selection, summaries and generations.
Delete expanded candidates and incumbent restores after collection. Keep no
new weights unless a later physical writer reproduces a promoted model.

## Final evidence

NanoQuant A and parity-lattice B were the only proxy promotions. NanoQuant
projected to 638,312,832 bytes and improved activation MSE 39.12%, but scored
0/12 with zero parse and 100% truncation. Trellis projected to 1,307,435,392
bytes and improved activation MSE 75.40%, but scored 0/30 with zero parse and
70% truncation. The same-invocation R18 B control scored `.886` at n=560.

The other five families failed their frozen proxy or size gate. This closes
training-free local representation transfer and sends the next round to direct
sequence training of the realized physical code map. Exact evidence is in
`archived-summary.json`; the durable interpretation is `../../../docs/checkpoints/CHECKPOINT-8.md`.
