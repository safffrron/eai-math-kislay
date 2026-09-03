"""Frozen contracts and numerical helpers for the Round-37 HART-Q checkpoint.

HART-Q is a project hypothesis, not a prior-art or novelty claim.  The round
separates ordinary on-policy distillation, downstream-hidden lookahead, native
Gated-DeltaNet boundary fidelity, and the complete hazard-aware objective.
Every trained result is a charged base-artifact-plus-LoRA representation.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

ROUND = "r37_hart_checkpoint"
ROOT = Path("checkpoints/r37")
EVIDENCE = Path("experiments/rounds") / ROUND
SOURCE = Path("checkpoints/r14_qwen3.5_short2500")
R34 = Path("checkpoints/r34/artifacts/mlp4_v24k.ptz")
XGDN = Path("checkpoints/r36/artifacts/x_gdn.ptz")
R13 = Path("checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz")
R18_ADAPTER = Path("checkpoints/r18/adapters/b_postq_jsd_r8")
CEILING = 1_863_965_619
MAX_NEW_TOKENS = 32_768
STOP_TOKEN_IDS = (248044, 248046)
# Each pair is the state after the third GDN block and after the following
# full-attention block.  This is the smallest cache that distinguishes native
# recurrent-boundary fidelity from generic four-layer hidden matching.
HIDDEN_LAYERS = tuple(value for end in range(4, 33, 4) for value in (end - 1, end))
# Last recurrent mixer immediately before each full-attention layer.  A forward
# pre-hook at its output projection exposes the state readout before it is
# mixed back into the residual stream; this is much smaller than serializing
# every full HxDk×Dv recurrent matrix.
GDN_READOUT_LAYERS = tuple(range(2, 32, 4))

# Only T=1 and the 32k cap are confirmed by the TA.  Keep both transparent
# interpretations instead of silently picking favorable undisclosed knobs.
POLICIES = {
    "ta": {
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": -1,
        "repetition_penalty": 1.0,
        "presence_penalty": 0.0,
    },
    "qwen": {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "repetition_penalty": 1.0,
        "presence_penalty": 1.5,
    },
}

ARMS = {
    # Matched capacity and data isolate the objective changes.
    "kd_all_r8": {
        "scope": "all",
        "rank": 8,
        "hidden_weight": 0.0,
        "state_weight": 0.0,
        "entropy_gamma": 0.0,
        "hazard_gamma": 0.0,
        "loop_weight": 0.0,
        "anchor_gamma": 0.0,
    },
    "lookahead_all_r8": {
        "scope": "all",
        "rank": 8,
        "hidden_weight": 0.05,
        "state_weight": 0.0,
        "entropy_gamma": 1.0,
        "hazard_gamma": 0.0,
        "loop_weight": 0.0,
        "anchor_gamma": 0.0,
    },
    "gdn_state_r16": {
        "scope": "gdn",
        "rank": 16,
        "hidden_weight": 0.10,
        "state_weight": 0.10,
        "entropy_gamma": 1.0,
        "hazard_gamma": 0.0,
        "loop_weight": 0.0,
        "anchor_gamma": 0.0,
    },
    "hart_gdn_r16": {
        "scope": "gdn",
        "rank": 16,
        "hidden_weight": 0.10,
        "state_weight": 0.10,
        "entropy_gamma": 2.0,
        "hazard_gamma": 3.0,
        "loop_weight": 0.10,
        "anchor_gamma": 1.0,
    },
    "hart_joint_r8": {
        "scope": "all",
        "rank": 8,
        "hidden_weight": 0.10,
        "state_weight": 0.10,
        "entropy_gamma": 2.0,
        "hazard_gamma": 3.0,
        "loop_weight": 0.10,
        "anchor_gamma": 1.0,
    },
}
TRAINED = tuple(ARMS)
CONTROLS = ("r34", "x_gdn", "week2_b")
ALL = CONTROLS + TRAINED


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: str | Path, value) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(output)


def problem_key(problem: str) -> str:
    normalized = re.sub(r"\s+", "", problem).replace("\\left", "").replace("\\right", "")
    return hashlib.sha256(normalized.encode()).hexdigest()


def repeated_token_positions(tokens: list[int], width: int = 6) -> list[int]:
    """Positions completing an n-gram already seen earlier in the response."""
    if width < 2:
        raise ValueError("repeat width must be at least two")
    seen: set[tuple[int, ...]] = set()
    repeated: list[int] = []
    for end in range(width - 1, len(tokens)):
        gram = tuple(tokens[end - width + 1 : end + 1])
        if gram in seen:
            repeated.append(end)
        seen.add(gram)
    return repeated


def critical_window(
    response_tokens: list[int], *, finished: bool, correct: bool, max_window: int = 1024
) -> dict:
    """Choose one deployment-conditioned window without discarding its prefix.

    Loop onset wins, then the terminal window.  Correct traces are anchors.
    Returned offsets are response-relative and the caller retains all preceding
    tokens for detached cache replay.
    """
    if len(response_tokens) < 4:
        raise ValueError("response is too short for a critical window")
    repeats = repeated_token_positions(response_tokens)
    dense_onset = None
    for index in repeats:
        nearby = sum(index - 256 <= other <= index for other in repeats)
        if nearby >= 4:
            dense_onset = index
            break
    if dense_onset is not None:
        start = max(0, dense_onset - max_window // 4)
        region = "loop"
    elif not finished:
        start = max(0, len(response_tokens) - max_window)
        region = "truncated_tail"
    elif correct:
        start = max(0, len(response_tokens) - max_window)
        region = "correct_anchor"
    else:
        start = max(0, len(response_tokens) - max_window)
        region = "finished_wrong_tail"
    stop = min(len(response_tokens), start + max_window)
    start = max(0, stop - max_window)
    repeat_set = set(repeats)
    return {
        "start": start,
        "stop": stop,
        "region": region,
        "loop_onset": dense_onset,
        "repeat_offsets": sorted(index - start for index in repeat_set if start <= index < stop),
    }


def evenly_spaced(length: int, count: int) -> list[int]:
    if length < 1 or count < 1:
        raise ValueError("positive length and count required")
    if count == 1:
        return [length - 1]
    if length <= count:
        return list(range(length))
    # Pure Python and deterministic, avoiding a Torch import in setup/smokes.
    values = {round(index * (length - 1) / (count - 1)) for index in range(count)}
    return sorted(values)


def exact_mcnemar(left: dict[str, dict], right: dict[str, dict]) -> dict:
    if set(left) != set(right):
        raise ValueError("paired populations differ")
    gained = [key for key in left if right[key]["correct"] and not left[key]["correct"]]
    lost = [key for key in left if left[key]["correct"] and not right[key]["correct"]]
    discordant = len(gained) + len(lost)
    if not discordant:
        p = 1.0
    else:
        tail = sum(math.comb(discordant, k) for k in range(min(len(gained), len(lost)) + 1))
        p = min(1.0, 2.0 * tail / 2**discordant)
    return {
        "gained": gained,
        "lost": lost,
        "net": len(gained) - len(lost),
        "discordant": discordant,
        "exact_mcnemar_p": p,
    }


def target_modules(scope: str) -> list[str]:
    gdn = ["in_proj_qkv", "in_proj_z", "out_proj"]
    if scope == "gdn":
        return gdn
    if scope == "all":
        return ["gate_proj", "up_proj", "down_proj", *gdn]
    raise ValueError(f"unsupported adapter scope: {scope}")


def gdn_readout_modules(model, layers=GDN_READOUT_LAYERS) -> list[tuple[int, object]]:
    """Resolve the exact recurrent readout boundary once per requested layer.

    PEFT adds wrapper prefixes to module names, so matching must be suffix based.
    At the same time, accepting zero or multiple matches would silently corrupt
    the teacher/student state objective; both cases are hard errors.
    """
    wanted = tuple(int(layer) for layer in layers)
    found: dict[int, object] = {}
    for name, module in model.named_modules():
        for layer in wanted:
            if not name.endswith(f"layers.{layer}.linear_attn.out_proj"):
                continue
            if layer in found:
                raise RuntimeError(f"duplicate GDN readout module for layer {layer}")
            found[layer] = module
            break
    missing = [layer for layer in wanted if layer not in found]
    if missing:
        raise RuntimeError(
            f"found {len(found)}/{len(wanted)} GDN output projections; missing {missing}"
        )
    return [(layer, found[layer]) for layer in wanted]
