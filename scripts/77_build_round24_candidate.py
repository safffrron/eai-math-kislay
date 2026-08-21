#!/usr/bin/env python3
"""Build one promoted Round-24 expanded generation candidate.

The output is a faithful BF16 expansion of the project-native mathematical
port.  Its report carries exact code-rate accounting but explicitly labels the
representation as projection-only; it cannot become a submission frontier
until a real compact writer reproduces the evaluated values.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import torch

from eaimath.artifact import load_artifact
from eaimath.embedding_predictor import predict_token_rows
from eaimath.frontier_closure import (
    binary_admm,
    e2m_asymmetric_ternary,
    expanded_rank_ternary,
    kronq_diagonal,
    parity_lattice_quantize,
    predictive_residual,
    recurrence_aware_ternary,
    uniform_quantize,
)
from eaimath.model import BUDGET_GROUPS, load_model, load_tokenizer, save_checkpoint


FAMILIES = (
    "twla",
    "nanoquant",
    "kronq",
    "trellis",
    "externd",
    "recurrent",
    "predictive",
)
PROTECTED = re.compile(r"A_log|dt_bias|conv1d|in_proj_a|in_proj_b|norm|bias")
EXCLUDED = re.compile(r"visual|vision_tower|(^|\.)mtp\.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--screen", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--fields", type=Path, required=True)
    parser.add_argument("--fisher", type=Path)
    parser.add_argument("--keep-ids", type=Path, required=True)
    parser.add_argument("--predictor-artifact", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def component(name: str) -> str:
    for group, pattern in BUDGET_GROUPS:
        if re.search(pattern, name):
            return group
    return "other"


def main() -> None:
    args = parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"refusing to overwrite candidate: {args.out}")
    screen = json.loads(args.screen.read_text())
    selection = json.loads(args.selection.read_text())
    if args.family not in selection.get("selected", {}).values():
        raise SystemExit(f"{args.family} is not in the frozen promotion selection")
    if not screen.get("promote"):
        raise SystemExit(f"{args.family} did not pass its representative promotion gate")
    fields = torch.load(args.fields, map_location="cpu", weights_only=False)
    fisher = None
    if args.fisher and args.fisher.is_file():
        fisher = torch.load(args.fisher, map_location="cpu", weights_only=False)
    input_moments = {} if fisher is None else fisher.get("second_moments", {})
    output_moments = {} if fisher is None else fisher.get("output_grad_second_moments", {})
    keep_ids = sorted(set(int(value) for value in json.loads(args.keep_ids.read_text())))
    if len(keep_ids) != 30_000:
        raise SystemExit(f"expected 30,000 retained ids, found {len(keep_ids)}")

    # Reuse the already charged tokenizer-derived predictor without retaining
    # the 1.6 GB base payload in memory during model conversion.
    artifact_payload = load_artifact(args.predictor_artifact)
    predictor = artifact_payload.get("embedding_predictor")
    if predictor is None:
        raise SystemExit("predictor artifact has no embedding predictor")
    tokenizer = load_tokenizer(args.model)
    predicted_embedding = predict_token_rows(predictor, tokenizer).to(torch.bfloat16)
    del artifact_payload, predictor

    model = load_model(
        args.model,
        dtype="bfloat16",
        device_map=None,
        multimodal=True,
    )
    selected_gdn = {name for role, name in fields["modules"].items() if role.startswith("gdn_")}
    selected_inputs = {
        name: fields["inputs"][role]
        for role, name in fields["modules"].items()
        if role.startswith("gdn_")
    }
    seen: set[int] = set()
    anchors: dict[str, torch.Tensor] = {}
    squared_error = 0.0
    squared_norm = 0.0
    converted = 0
    factor_bytes = 0
    started = time.time()

    with torch.no_grad():
        for index, (name, parameter) in enumerate(model.named_parameters(), 1):
            if EXCLUDED.search(name):
                continue
            pointer = parameter.data_ptr()
            if pointer and pointer in seen:
                continue
            if pointer:
                seen.add(pointer)
            group = component(name)
            if PROTECTED.search(name) or group not in {
                "mlp",
                "linear_attn",
                "full_attn",
                "embed",
            }:
                continue
            original = parameter.detach().to(args.device)
            module_name = name.removesuffix(".weight")
            input_importance = input_moments.get(module_name)
            output_importance = output_moments.get(module_name)
            if input_importance is not None:
                input_importance = input_importance.to(args.device)
            if output_importance is not None:
                output_importance = output_importance.to(args.device)

            if group == "embed" and parameter.ndim == 2:
                bits = 4 if args.family == "externd" else 8
                restored = predicted_embedding.to(args.device)
                ids = torch.tensor(keep_ids, device=args.device)
                selected = original.index_select(0, ids)
                selected = uniform_quantize(selected, bits=bits, group_size=128)
                restored.index_copy_(0, ids, selected)
            elif args.family == "twla":
                restored = (
                    e2m_asymmetric_ternary(original, importance=input_importance, group_size=256)
                    if group in {"mlp", "linear_attn"}
                    else uniform_quantize(original, bits=3, group_size=128)
                )
            elif args.family == "nanoquant":
                restored = (
                    binary_admm(
                        original,
                        importance=input_importance,
                        group_size=256,
                        iterations=12,
                    )
                    if group in {"mlp", "linear_attn"}
                    else uniform_quantize(original, bits=3, group_size=128)
                )
            elif args.family == "kronq":
                bits = 3 if group in {"mlp", "linear_attn"} else 8
                restored = kronq_diagonal(
                    original,
                    input_importance=input_importance,
                    output_importance=output_importance,
                    bits=bits,
                    group_size=128,
                )
            elif args.family == "trellis":
                restored = (
                    parity_lattice_quantize(original)
                    if group in {"mlp", "linear_attn"}
                    else uniform_quantize(original, bits=8, group_size=128)
                )
            elif args.family == "externd":
                if group in {"mlp", "linear_attn"} and parameter.ndim == 2:
                    restored, used = expanded_rank_ternary(original, rank_ratio=1.25, max_rank=64)
                    factor_bytes += used
                else:
                    restored = uniform_quantize(original, bits=6, group_size=128)
            elif args.family == "recurrent":
                restored = e2m_asymmetric_ternary(
                    original,
                    importance=input_importance,
                    group_size=256,
                )
                if module_name in selected_gdn and module_name in selected_inputs:
                    samples = selected_inputs[module_name]
                    if samples.shape[1] == original.shape[1] and original.numel() <= 30_000_000:
                        restored = recurrence_aware_ternary(
                            original.float(),
                            samples[:512].to(args.device),
                            steps=12,
                        )
            elif args.family == "predictive":
                if group == "mlp" and parameter.ndim == 2:
                    suffix = name.split(".mlp.", 1)[1]
                    reference = anchors.get(suffix)
                    if reference is None or reference.shape != original.shape:
                        restored = uniform_quantize(original, bits=4, group_size=128)
                    else:
                        restored, _ = predictive_residual(
                            reference.to(args.device), original, residual_bits=2
                        )
                    anchors[suffix] = restored.detach().cpu()
                else:
                    bits = 3 if group == "linear_attn" else 8
                    restored = uniform_quantize(original, bits=bits, group_size=128)
            else:
                raise AssertionError(args.family)

            delta = original.float() - restored.float()
            squared_error += float(delta.square().sum())
            squared_norm += float(original.float().square().sum())
            parameter.data.copy_(restored.to(parameter.device, dtype=parameter.dtype))
            converted += 1
            del original, restored, delta
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if index % 50 == 0:
                print(
                    f"[{args.family}] converted through parameter {index}; eligible={converted}",
                    flush=True,
                )

    args.out.mkdir(parents=True, exist_ok=True)
    copied = save_checkpoint(model, args.out, source_model=args.model)
    keep_set = set(keep_ids)
    suppressed = [
        token_id for token_id in range(predicted_embedding.shape[0]) if token_id not in keep_set
    ]
    model.generation_config.suppress_tokens = suppressed
    model.generation_config.save_pretrained(args.out)
    (args.out / "keep_ids.json").write_text(json.dumps(keep_ids))
    report = {
        "format": "eaimath-r24-expanded-candidate-v1",
        "family": args.family,
        "band": screen["band"],
        "projected_representation_bytes": screen["projected_representation_bytes"],
        "ceiling_bytes": screen["ceiling_bytes"],
        "physical_status": "projected_only_not_submission_eligible",
        "converted_unique_tensors": converted,
        "factor_payload_bytes": factor_bytes,
        "relative_weight_error": math.sqrt(squared_error / max(squared_norm, 1e-12)),
        "stored_vocab_rows": len(keep_ids),
        "token_predictor_charged": True,
        "auxiliary_files": copied,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    report_path = args.out / "round24_candidate_report.json"
    report_temporary = report_path.with_suffix(report_path.suffix + ".tmp")
    report_temporary.write_text(json.dumps(report, indent=2) + "\n")
    report_temporary.replace(report_path)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
