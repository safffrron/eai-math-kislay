# Checkpoint 8 — Round 24 frontier closure

Date: 21 August 2026

Scope: post-Week-2 research checkpoint closing the remaining training-free
changed-representation branches before direct discrete training

Model: `Qwen/Qwen3.5-4B`

## Outcome

Round 24 completed all 31 stages in 1 hour 11 minutes. It audited four pinned
upstream implementations, screened seven changed-premise families on real
Qwen3.5 activations, froze promotion before generation, and evaluated every
proxy winner. No candidate moved a frontier.

| candidate | band | proxy result | whole-model result | verdict |
|---|---:|---:|---:|---|
| NanoQuant latent binary | A | 39.12% activation-MSE and 37.47% recurrence gain; 638.3 MB | 0/12, parse 0, 100% truncation | closed as a training-free whole-model transfer |
| parity/trellis lattice | B | 75.40% activation-MSE and 45.92% recurrence gain; 1.307 GB | 0/30, parse 0, 70% truncation | local lattice geometry does not preserve the network function |
| recurrence-aware ternary | A | 32.82% activation-MSE and 67.72% recurrence gain | 919.5 MB, outside A | useful proxy signal, invalid representation |
| TWLA asymmetric ternary | A | 5.23% activation-MSE gain | 919.5 MB, outside A | rejected on both effect and size |
| KronQ diagonal | B | −71.60% activation-MSE gain | in band | rejected before generation |
| ExTernD factorization | C | catastrophic local error | in band | rejected before generation |
| predictive inter-layer residual | B | 13.35% activation-MSE, 6.67% recurrence gain | in band | below frozen promotion gate |

The same-invocation physical R18 B control scores `.870` at n=100 and `.886`
at n=560 (parse `.964`, truncation `.041`, accuracy when finished `.922`).
This is consistent with the established high-.88 B regime and confirms that
the evaluation path itself was healthy.

## Technical conclusion

The round falsifies the last reasonable form of “find a better local geometry,
apply it independently, then hope the whole model remains coherent.” Extremely
large local proxy gains still produced zero mathematical answers after 32k
tokens. The mismatch is global and sequential, especially across Qwen3.5's
recurrent GDN blocks.

Round 25 therefore changes the optimization object. It starts from the exact
physical W3/W4 GPTQ artifact, exposes bounded integer code shifts through a
straight-through estimator during every forward pass, trains those realized
codes against the short-model teacher distribution, and writes the selected
integer codes back into the original packed stream. There is no continuous
adapter to project afterward and no extra submission payload.

## Frozen frontier entering Round 25

| bucket | best observed | robust reference | action |
|---|---:|---:|---|
| A / 10% | no correct candidate | none | do not spend another round on cold/local A transforms |
| B / 20% | R18 grouped-JSD `.896` historical; `.886` R24 matched | R13 physical `.879` historical | direct code-space sequence training |
| C / 40% | R18 `.946` historical | block-64 `.93` regime | freeze; no new C allocation without a changed premise |

Exact machine-readable evidence is frozen in
`experiments/rounds/r24_frontier_closure/archived-summary.json`.
