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


def resolve_safetensor_files(source: Path, tensor_name: str | None = None) -> list[Path]:
    """Resolve either a single-file or indexed/sharded safetensors checkpoint."""
    source = Path(source)
    index = source / "model.safetensors.index.json"
    if index.is_file():
        payload = json.loads(index.read_text())
        weight_map = payload.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"invalid or empty safetensors index: {index}")
        if tensor_name is not None:
            if tensor_name not in weight_map:
                raise KeyError(f"tensor absent from safetensors index: {tensor_name}")
            files = [source / weight_map[tensor_name]]
        else:
            files = sorted({source / name for name in weight_map.values()})
    else:
        files = sorted(source.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(
            f"no safetensors weights found in {source}; expected a single model file "
            "or model.safetensors.index.json"
        )
    missing = [path for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "safetensors checkpoint references missing files:\n  "
            + "\n  ".join(str(path) for path in missing)
        )
    return files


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
