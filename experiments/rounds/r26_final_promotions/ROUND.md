# Round 26 — final physical promotions before new territory

Round 25 closed twelve of fourteen remaining bounded premises. Learned
butterfly rotations and succinct binary-plus-sparse residuals alone passed
their relative-error gates, while retaining high absolute NMSE. Round 26 gives
each family exactly one physical whole-model promotion campaign and then closes
the known-method phase.

## Questions

1. Does the butterfly gain survive A-compatible binary/ternary widths, held-out
   activations, all Qwen3.5 layers, exact angle bytes, and generation?
2. Does the sparse-residual gain survive an actual fixed-rate codec, exact
   positions/values/scales, the 840 MB ceiling, and generation?
3. If a family survives, is its gain caused by activation-aware selection or
   merely by extra parameters?
4. Do the two mechanisms compose, or does their interaction erase one gain?

## Physical portfolio

Every artifact keeps full attention at three bits, retains 30,000 original-id
embedding rows at eight bits with the established token predictor, preserves
the recurrent control tensors in BF16, and is charged by actual artifact plus
sidecar bytes.

| candidate | changed premise | causal comparison |
|---|---|---|
| `a_scalar_control` | ternary MLP + binary GDN | matched no-promotion baseline |
| `a_butterfly_uniform` | learned block-256 orthogonal transforms | uniform weight loss |
| `a_butterfly_activation` | same representation and bytes | activation-weighted loss |
| `a_sparse_magnitude` | binary base + 8/256 int8 residuals | largest residuals |
| `a_sparse_activation` | identical bytes | activation-weighted residuals |
| `a_hybrid_activation` | butterfly then sparse residual | built only if both families achieve nonzero n=12 correctness |

Butterfly angles are FP16 and fully charged. The transform is inverted during
BF16 reconstruction, so generation evaluates exactly the representation that
is stored. Sparse artifacts store one sign bit per weight, BF16 base/residual
scales, explicit group-local positions, and int8 residual codes. No analytic
or uncharged representation claim is accepted.

## Funnel and closure rule

All five unconditional candidates are built once. The bridge uses disjoint
halves of train-trace activations to expose proxy overfit, but cannot cancel a
promotion already earned in Round 25.

- n=12 → n=30 requires at least one correct answer and parse ≥ `.50`;
- n=30 → n=100 requires accuracy ≥ `.10` and parse ≥ `.70`;
- only the frozen n=100 winner reaches n=560, and only if accuracy ≥ `.30`;
- a family that fails n=12 is closed immediately, regardless of local MSE;
- no rank, seed, radius, exception-count, or decoding sweep follows a failure.

The runner is resumable at 41 weighted stages, reports progress every 30
minutes, and deletes every BF16 restore plus every large artifact that fails
the n=100 checkpoint floor after evidence collection. If no candidate attains
nonzero correctness, Round 27 is the first entirely new-method round.
Its vLLM reservation defaults to `.50` rather than `.90` because generation is
batch two and Pandu is shared; `ROUND26_GPU_MEMORY_UTILIZATION` remains an
explicit override for a more heavily occupied device.

## Research basis

The butterfly formulation follows the structured Givens parameterization and
layer-adaptive motivation of ButterflyQuant, but uses the project's exact
binary/ternary artifact and reconstruction objective. The sparse formulation
uses the dense-plus-sparse principle established by SqueezeLLM and SpQR, with a
project-native fixed-rate group codec so every byte and reconstruction step is
auditable.
