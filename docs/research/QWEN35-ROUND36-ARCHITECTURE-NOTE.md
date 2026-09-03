# Qwen3.5 architecture delta for Round 36

This is a focused research note, not a second general architecture survey.
The project already classifies every Qwen3.5-4B tensor and has exercised all
248 linear modules.

The text decoder has 32 layers. Full attention appears every fourth layer
(3, 7, …, 31); the other 24 layers use Gated DeltaNet. GDN projects Q/K/V and
gates, applies a short causal convolution, and updates a fixed-size recurrent
state before a gated normalization and output projection. A SwiGLU MLP follows
in every layer. This makes three causally distinct quantization regions: MLP,
recurrent GDN, and periodic full attention.

Round 35 established the relevant runtime fact locally: native cached replay
did not meet its 2% all-linear input-parity gate, so it used complete-sequence
capture. That does not imply the implementation is wrong; chunked prefill and
recurrent decoding are distinct numerical paths. It does mean that a proxy
which independently minimizes each linear output can miss accumulated state
and policy effects.

Round 36 tests the smallest architecture-aware intervention: splice exact W4
entries from the healthier AutoRound-200 checkpoint into the reproducible R34
base by component, depth, per-matrix activation error, per-layer error, and a
two-state Viterbi path with a switching penalty. These candidates add no
runtime module or side information. Duplicate paths are rejected rather than
evaluated twice. If a coherent region graft wins under fresh temperature-one
evaluation, it localizes where learned rounding helps. If none wins, another
round of independent local reconstruction is not justified; a future learned
method must optimize the native recurrent decode trajectory itself.

## Result

The early-depth splice won the predeclared reused-set challenger composite but
failed the post-nomination audit: 129/335 on RIMO versus R34's 149/335, with
19 gains and 39 losses (`p=.01193`). It truncated 181 responses versus R34's
152 while remaining slightly more accurate conditional on finishing. This is
direct evidence that early quantizer choices alter recurrent trajectory
stability in a way that local activation error and the old MATH-heavy aggregate
do not predict.

The component conclusion is deliberately bounded. GDN-only was the strongest
graft under neutral T1 on the reused set (498/560, 41 truncations), but equal
weight on Qwen-card sampling selected the early-depth splice and only that
nominee received RIMO. The result closes the exact selected splice and its
selection rule, not a fresh-data claim against GDN-only grafting.

Primary references:

- [Transformers Qwen3.5 model documentation](https://github.com/huggingface/transformers/blob/main/docs/source/en/model_doc/qwen3_5.md)
- [Transformers Qwen3.5 implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modular_qwen3_5.py)
- [Qwen3.5-4B configuration](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json)
- [Gated DeltaNet-2](https://arxiv.org/abs/2605.22791)
