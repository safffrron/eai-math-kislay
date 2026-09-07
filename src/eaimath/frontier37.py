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
from collections import deque
from pathlib import Path

# Revision 1 may already be running on Pandu. Separate every changed result,
# rollout, adapter and progress marker rather than silently mixing protocols.
REVISION = 2
ROUND = "r37_hart_checkpoint/revision2"
ROOT = Path("checkpoints/r37/revision2")
DATA = Path("data/r37/revision2")
EVIDENCE = Path("experiments/rounds") / ROUND
SOURCE = Path("checkpoints/r14_qwen3.5_short2500")
R34 = Path("checkpoints/r34/artifacts/mlp4_v24k.ptz")
XGDN = Path("checkpoints/r36/artifacts/x_gdn.ptz")
R13 = Path("checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz")
R18_ADAPTER = Path("checkpoints/r18/adapters/b_postq_jsd_r8")
CEILING = 1_863_965_619
MAX_NEW_TOKENS = 32_768
STOP_TOKEN_IDS = (248044, 248046)
AUDITS = (
    ("rimo235", DATA / "hard_audit235.jsonl", 235, 3706),
    ("rimo235_repeat", DATA / "hard_audit235.jsonl", 235, 3716),
    ("contest63", Path("data/r36/contest63.jsonl"), 63, 3707),
    ("contest63_repeat", Path("data/r36/contest63.jsonl"), 63, 3717),
)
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
        "entropy_gamma": 0.0,
        "hazard_gamma": 0.0,
        "loop_weight": 0.0,
        "anchor_gamma": 0.0,
    },
    "gdn_kd_r16": {
        "scope": "gdn", "rank": 16, "hidden_weight": 0.0, "state_weight": 0.0,
        "entropy_gamma": 0.0, "hazard_gamma": 0.0, "loop_weight": 0.0,
        "anchor_gamma": 0.0,
    },
    "gdn_state_r16": {
        "scope": "gdn",
        "rank": 16,
        "hidden_weight": 0.0,
        "state_weight": 0.10,
        "entropy_gamma": 0.0,
        "hazard_gamma": 0.0,
        "loop_weight": 0.0,
        "anchor_gamma": 0.0,
    },
    "hart_gdn_r16": {
        "scope": "gdn",
        "rank": 16,
        "hidden_weight": 0.0,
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
# Correct-path cross entropy includes the actual stopping token. This is an
# explicit behavioral anchor, not merely increased teacher-KL weight described
# as a "trust region". It is part of the HART bundle, not an isolated ablation.
for _arm in ARMS.values():
    _arm["anchor_ce_weight"] = .05 if _arm["anchor_gamma"] else 0.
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
    # A verified successful path is an anchor even if its mathematical notation
    # repeats. Never use a correct path as an unlikelihood negative.
    repeats = [] if correct and finished else repeated_token_positions(response_tokens)
    dense_onset = None
    recent: deque[int] = deque()
    consecutive = 0
    previous = -2
    for index in repeats:
        recent.append(index)
        while recent[0] < index - 63:
            recent.popleft()
        consecutive = consecutive + 1 if index == previous + 1 else 1
        previous = index
        if len(recent) >= 32 and consecutive >= 12:
            dense_onset = max(0, index - consecutive + 1)
            break
    if correct and finished:
        start = max(0, len(response_tokens) - max_window)
        region = "correct_anchor"
    elif dense_onset is not None:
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


def select_windows(candidates: list[dict], train_limit: int = 256, validation_limit: int = 64):
    """Independent split quotas and one problem per first pass protect power.

    Reserve at least a quarter of each split for correct anchors when available;
    prioritize failures inside each split, never validation ahead of training.
    """
    selected = []
    for split, limit in (("train", train_limit), ("validation", validation_limit)):
        population = [r for r in candidates if r["split"] == split]
        failures = [r for r in population if not (r["correct"] and r["finished"])]
        anchors = [r for r in population if r["correct"] and r["finished"]]
        def diverse(rows):
            rows = sorted(rows, key=lambda r: (r["region"] != "loop", -r["response_tokens"], r["record_id"]))
            seen, first, rest = set(), [], []
            for row in rows:
                (rest if row["example_id"] in seen else first).append(row)
                seen.add(row["example_id"])
            return first + rest
        failures, anchors = diverse(failures), diverse(anchors)
        take_fail = min(len(failures), limit - min(len(anchors), limit // 4))
        chosen = failures[:take_fail] + anchors[:limit - take_fail]
        chosen += failures[take_fail:take_fail + limit - len(chosen)]
        selected.extend(chosen)
    return selected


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


def paired_seed_statistics(left_runs: list[dict], right_runs: list[dict], draws: int = 5000) -> dict:
    """Bootstrap problems, not repeated generations as independent questions.

    Both sampling draws for each question move together in each resample.
    Intervals are conditional on the two fixed seeds and an exposed benchmark;
    they do not quantify all serving variance or erase adaptive reuse.
    """
    import numpy as np

    if not left_runs or len(left_runs) != len(right_runs):
        raise ValueError("paired seed counts differ or are empty")
    keys = sorted(left_runs[0])
    if not keys or any(set(run) != set(keys) for run in [*left_runs, *right_runs]):
        raise ValueError("paired seed populations differ or are empty")
    differences = np.array([[int(right[k]["correct"]) - int(left[k]["correct"]) for k in keys]
                            for left, right in zip(left_runs, right_runs)], dtype=float)
    means = differences.mean(0)
    rng = np.random.default_rng(3738)
    distribution = means[rng.integers(0, len(keys), size=(draws, len(keys)))].mean(1)
    interval = np.quantile(distribution, [.025, .975]).tolist()
    return {"unique_questions": len(keys), "seeds": len(left_runs),
            "per_seed_net": differences.sum(1).astype(int).tolist(),
            "mean_accuracy_delta": float(means.mean()), "clustered_95pct_interval": interval,
            "supported_positive_at_95pct": interval[0] > 0.,
            "caveat": "question-clustered, conditional on fixed seeds; previously exposed IDs, not unseen generalization"}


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
