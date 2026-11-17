# Library map

Modules remain import-compatible with historical runners and standalone release
exporters. **Do not rename codecs or delete a round module just because the
round finished:** retained artifacts and later training often depend on it.

| Area | Modules |
|---|---|
| Model and evaluation | `model`, `data`, `answers`, `evaluate`, `generate`, `vllm_backend`, `gptq_backend` |
| Quantization and physical encoding | `quantize`, `pack`, `artifact`, `adaptive_artifact`, `artifact_refine`, `rate_distortion` |
| Current offline release path | `week5_container`, `week5_restore`, `week5_budget`, `embedding_predictor` |
| Structural/low-bit research | `sharing`, `delta_sharing`, `gauge`, `extreme_quant`, `a_promotion`, `frontier_physical` |
| Training research | `code_qat`, `qad_grid`, `structured_qad`, `recurrent37`, `peft_compat` |
| Historical bounded screens | `frontier_closure`, `tree_exhaustion` |
| R35–47 contracts/helpers | `frontier35` through `frontier47` |
| R48 canonical PTQ/source integration | `frontier48` (scope/export), `trellis48` (pinned QTIP math, portable inverse), `author48` (attributed NVFP4/INT4 author models) |
| R49 precision and fixed-code recovery | `frontier49` (recipes, exact fused-BF16 gains/restore, immutable R48 evaluator facade, physical commit/reuse) |
| R50 stronger-teacher distillation | `frontier50` (matched8k/30k recipes, existing-A centroid/residual tree, B/C corrections, exact physical export and reused evaluator) |
| R51 dense contest learning | `frontier51` (A/B contracts/export), `learning51` (dense CE/LUT), `additive51` (author AQLM), `pv51` (author global PV/native BF16), `block51` (author affine / adapted ternary-tree full QAT) |
| R52 final frontier | `frontier52` (A/B contracts), `vendor52` (author pins), `entropy52` (actual ANS/WaterSIC/Babai), `ptq52` (bounded fields/best-BF16 fit), `learning52` (deletion/cross-head KL) |
| Records and workspace | `ledger`, `buckets`, `workspace`, `legacy_evidence` |

`buckets`/early fake-quantization sizes describe legacy research conventions;
current submissions require actual container bytes and the TA's denominator.
`legacy_evidence` intentionally preserves the R17–22 filename/pairing contract;
newer evaluators have different populations and policies.

The R39–43 modules also re-export helpers consumed by `import *` in frozen
runners. Some lint “unused import” reports are real compatibility interfaces,
not dead code. Avoid broad automated import cleanup in those modules. New code
should use explicit imports and small shared helpers instead of extending this
chain. The duplication inside `submissions/` supports self-contained releases.

Tests under `tests/` cover codecs, tiny models and workflow contracts. Full4B
CUDA behavior and actual byte sizes still need Pandu validation; a CPU test
pass alone is not an official submission verification.
