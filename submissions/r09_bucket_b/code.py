"""Round 9 Bucket-B compression/decompression entry points.

For the local starter evaluator, ``convert_from_hf_checkpoint`` reads the
already calibrated GPTQ source and trace corpus from the two environment
variables documented below.  The compressed artifact itself is self-contained;
``convert_to_hf_checkpoint`` needs only that artifact and the original model
identifier used by the course interface.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from eaimath.artifact import (
    dequantize_gptq_model,
    pack_model_state,
    read_trace_texts,
    restore_artifact,
    save_artifact,
)
from eaimath.model import load_tokenizer
from eaimath.vocab import build_keep_set, token_frequencies


def convert_from_hf_checkpoint(
    model_name: str,
    output_path: str,
    sparsity: float = 0.5,
) -> None:
    """Create B0 from the calibrated local GPTQ source.

    Required environment variables for reproduction:

    - ``EAIMATH_GPTQ_SOURCE``: Round 8 ``m3l3a8e8`` GAR checkpoint.
    - ``EAIMATH_VOCAB_CORPUS``: verified MATH-training trace JSONL.

    ``sparsity`` is accepted only because the supplied evaluator always passes
    it.  This recipe does not use pruning.
    """
    _ = sparsity
    source = Path(os.environ.get("EAIMATH_GPTQ_SOURCE", "checkpoints/r08_gptq_m3l3a8e8"))
    corpus = Path(os.environ.get("EAIMATH_VOCAB_CORPUS", "data/traces.jsonl"))
    if not source.is_dir() or not corpus.is_file():
        raise FileNotFoundError(
            "Round 9 compression requires EAIMATH_GPTQ_SOURCE and "
            "EAIMATH_VOCAB_CORPUS (or the documented default paths)"
        )
    source_config_path = source / "experiment_config.json"
    source_config = json.loads(source_config_path.read_text())
    expected_bits = {"mlp": 3, "linear_attn": 3, "full_attn": 8, "embed": 8}
    if (
        source_config.get("bits") != expected_bits
        or set(source_config.get("gptq_components", [])) != {"mlp", "linear_attn"}
        or source_config.get("activation_order") != "gar"
    ):
        raise ValueError("EAIMATH_GPTQ_SOURCE is not the validated m3l3a8e8 GAR checkpoint")
    texts, corpus_stats = read_trace_texts([corpus])
    tokenizer = load_tokenizer(str(source))
    keep = build_keep_set(token_frequencies(texts, tokenizer), tokenizer, 30_000)
    loaded, model, replaced, exact_weights, capture_error = dequantize_gptq_model(source)
    if capture_error != 0.0:
        raise RuntimeError(f"GPTQ code extraction error: {capture_error}")
    payload, _ = pack_model_state(
        model.state_dict(),
        keep["keep_ids"],
        group_size=128,
        exact_entries=exact_weights,
    )
    payload["source"] = {
        "base_model": model_name,
        "gptq_source": str(source),
        "corpus": str(corpus),
        "corpus_stats": corpus_stats,
        "gptq_linears": replaced,
    }
    save_artifact(payload, Path(output_path))
    del model, loaded


def convert_to_hf_checkpoint(
    model_name: str,
    checkpoint_path: str,
    output_path: str,
) -> None:
    """Restore the self-contained artifact to a full BF16 HF checkpoint."""
    report = restore_artifact(
        model_name,
        checkpoint_path,
        output_path,
        embedding_fill="zero",
    )
    Path(output_path, "submission_report.json").write_text(json.dumps(report, indent=2))
