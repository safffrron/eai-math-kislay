"""Frozen contract and artifact-selection helpers for Round 36."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROUND = "r36_policy_architecture_frontier"
ROOT = Path("checkpoints/r36")
EVIDENCE = Path("experiments/rounds") / ROUND
SOURCE = Path("checkpoints/r14_qwen3.5_short2500")
R34 = Path("checkpoints/r34/artifacts/mlp4_v24k.ptz")
AR200 = Path("checkpoints/r35/artifacts/ar_200.ptz")
CEILING = 1_863_965_619
CONTROLS = ("r34", "ar_200")
FIXED_GRAFTS = ("x_mlp", "x_gdn", "x_full", "x_early", "x_late")
LEARNED_GRAFTS = ("x_actbest", "x_layerbest", "x_viterbi")
CHALLENGERS = FIXED_GRAFTS + LEARNED_GRAFTS
ALL = CONTROLS + CHALLENGERS
POLICIES = {
    # TA confirmed T=1 and 32k. The other knobs were not disclosed, hence the
    # neutral policy is explicitly a proxy rather than fabricated certainty.
    "ta": {"temperature": 1.0, "top_p": 1.0, "top_k": -1,
           "repetition_penalty": 1.0, "presence_penalty": 0.0},
    "qwen": {"temperature": 1.0, "top_p": .95, "top_k": 20,
             "repetition_penalty": 1.0, "presence_penalty": 1.5},
    "det": {"temperature": 0.0, "top_p": 1.0, "top_k": -1,
            "repetition_penalty": 1.2, "presence_penalty": 0.0},
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def layer_index(name: str) -> int:
    match = re.search(r"\.layers\.(\d+)\.", name)
    if not match:
        raise ValueError(f"body matrix has no layer index: {name}")
    return int(match.group(1))


def role(name: str) -> str:
    if ".mlp." in name:
        return "mlp"
    if ".linear_attn." in name:
        return "gdn"
    if ".self_attn." in name:
        return "full"
    raise ValueError(f"unclassified body matrix: {name}")


def fixed_choice(arm: str, name: str) -> bool:
    """True means take this exact matrix entry from AutoRound-200."""
    if arm == "x_mlp":
        return role(name) == "mlp"
    if arm == "x_gdn":
        return role(name) == "gdn"
    if arm == "x_full":
        return role(name) == "full"
    if arm == "x_early":
        return layer_index(name) < 16
    if arm == "x_late":
        return layer_index(name) >= 16
    raise ValueError(arm)


def viterbi_binary(costs: list[tuple[float, float]], penalty: float) -> list[int]:
    """Minimum-cost two-state layer path with a charged switch penalty."""
    if not costs or penalty < 0:
        raise ValueError("nonempty costs and nonnegative penalty required")
    score = [costs[0][0], costs[0][1]]
    parents: list[list[int]] = []
    for left, right in costs[1:]:
        nxt, parent = [], []
        for state, local in enumerate((left, right)):
            options = [score[old] + (penalty if old != state else 0) for old in (0, 1)]
            old = min((0, 1), key=lambda x: (options[x], x))
            nxt.append(options[old] + local)
            parent.append(old)
        score = nxt
        parents.append(parent)
    state = min((0, 1), key=lambda x: (score[x], x))
    path = [state]
    for parent in reversed(parents):
        state = parent[state]
        path.append(state)
    return list(reversed(path))
