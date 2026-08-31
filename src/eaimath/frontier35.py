"""Round-35 numerical primitives and frozen experimental contract.

Paired-state residual regression is a research hypothesis, not a claim of a
new low-rank factorization algorithm. The solver is reduced-rank ridge
regression; the novelty candidate is its trajectory/anchor target design.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from numbers import Integral
from pathlib import Path

import numpy as np
import torch

ROUND = "r35_paired_state_frontier"
ROOT = Path("checkpoints/r35")
EVIDENCE = Path("experiments/rounds") / ROUND
SOURCE = Path("checkpoints/r14_qwen3.5_short2500")
BASE = Path("checkpoints/r34/artifacts/mlp4_v24k.ptz")
R13 = Path("checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz")
CEILING = 1_863_965_619
DATA_REVISION = "21a5633873b6a120296cce3e2df9d5550074f4a3"
AUTO_ROUND_VERSION = "0.14.2"
AUTO_ROUND_WHEEL_SHA256 = "4265c11d33a6f688c211bfed87e4698b685473efe1d6faf95d744a3f7c19ca24"
VOCAB_ARMS = ("v24_e8", "v30_e4", "v30_e8")
ROUNDING_ARMS = ("ar_rtn", "ar_200")
RESIDUAL_ARMS = ("local_r16", "paired_r16", "tail_r16", "guard_r16")
CHALLENGERS = VOCAB_ARMS + ROUNDING_ARMS + RESIDUAL_ARMS
CONTROLS = ("r34", "r13")


def single_sequence_ids(encoded, *, allow_empty: bool = False) -> list[int]:
    """Normalize one tokenizer result without changing any tokens.

    Transformers 5.14 chat templates can return BatchEncoding (a Mapping,
    NOT a dict), even without return_tensors. Accept the list and singleton
    batch forms too, but never flatten multiple prompts into one trajectory.
    """
    if isinstance(encoded, Mapping):
        if "input_ids" not in encoded:
            raise ValueError("tokenizer result has no input_ids")
        encoded = encoded["input_ids"]
    if isinstance(encoded, torch.Tensor):
        encoded = encoded.detach().cpu().tolist()
    elif isinstance(encoded, np.ndarray):
        encoded = encoded.tolist()
    if isinstance(encoded, (list, tuple)) and len(encoded) == 1 and isinstance(encoded[0], (list, tuple)):
        encoded = encoded[0]
    if not isinstance(encoded, (list, tuple)) or (not encoded and not allow_empty) or any(
        not isinstance(token, Integral) or isinstance(token, bool) or token < 0 for token in encoded
    ):
        raise ValueError("expected one sequence of nonnegative integer token IDs (nonempty unless allowed)")
    return [int(token) for token in encoded]


def text_quantization_view(conditional):
    """Official text forward over the SAME Qwen body/head parameter objects.

    AutoRound's multimodal route asks for an image processor even for token-ID
    DataLoaders. Use Qwen's native causal text wrapper for calibration only;
    deployed artifacts still restore the original conditional-generation
    architecture required by vLLM. No model substitution or weight copying.
    """
    from transformers import Qwen3_5ForCausalLM
    with torch.device("meta"):
        text = Qwen3_5ForCausalLM(conditional.config.text_config)
    text.model = conditional.model.language_model
    text.lm_head = conditional.lm_head
    text.eval()
    return text


def unpadded_hybrid_quantization_hooks(model):
    """Adapt AutoRound's shared block-input mask to Qwen's two block types.

    AutoRound deliberately zeros the final position of its otherwise unpadded
    calibration mask. The first recurrent block caches this 2D key-validity
    mask, but full attention needs a 4D causal mask. Preserve EVERY masked key
    while adding causality; do not silently discard AutoRound's final zero.
    Existing 4D masks and None are already native and remain untouched.
    """
    def hook(_module, args, kwargs):
        mask = kwargs.get("attention_mask")
        if isinstance(mask, torch.Tensor) and mask.ndim == 2:
            hidden = kwargs.get("hidden_states", args[0] if args else None)
            if (hidden is None or hidden.shape[:2] != mask.shape
                    or kwargs.get("past_key_values") is not None
                    or not bool(((mask == 0) | (mask == 1)).all())):
                raise ValueError("AutoRound hybrid calibration requires a binary, uncached 2D mask")
            length = mask.shape[1]
            causal = torch.ones((length, length), device=mask.device, dtype=torch.bool).tril()
            kwargs = {**kwargs, "attention_mask": causal[None, None] & mask[:, None, None, :].bool()}
        return args, kwargs
    return [m.register_forward_pre_hook(hook, with_kwargs=True)
            for n, m in model.named_modules() if n.endswith(".self_attn")]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def problem_key(problem: str) -> str:
    # Deliberately aggressive normalization: safer to exclude a false match
    # than to call a whitespace/LaTeX variant an independent confirmation.
    normalized = re.sub(r"\s+", "", problem).replace("\\left", "").replace("\\right", "")
    return hashlib.sha256(normalized.encode()).hexdigest()


def tree_hash(value) -> str:
    h = hashlib.sha256()

    def visit(x):
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().contiguous()
            h.update(str((str(x.dtype), tuple(x.shape))).encode())
            h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(x, dict):
            for k in sorted(x):
                h.update(k.encode())
                visit(x[k])
        elif isinstance(x, (list, tuple)):
            for v in x:
                visit(v)
        else:
            h.update(json.dumps(x, sort_keys=True).encode())
    visit(value)
    return h.hexdigest()


def body_names(payload: dict) -> list[str]:
    names = sorted(k for k, v in payload["state_dict"].items() if v["kind"] == "gptq_codes")
    if len(names) != 168 or any(payload["state_dict"][k]["bits"] != 4 for k in names):
        raise ValueError("Round 35 requires R34's exact 168 W4 GPTQ body matrices")
    return names


def exact_rounding_entry(weight: torch.Tensor, scale: torch.Tensor, zero,
                         group: int = 128, bits: int = 4) -> dict:
    """Capture AutoRound's grid, never RTN-quantize its tuned weights again.

    The shared GPTQ-code decoder multiplies in scale dtype. Test that its
    decoded BF16 weight equals the tuned source exactly, including BF16 scale
    arithmetic. A library fallback or incompatible grid fails closed.
    """
    from eaimath.artifact import unpack_gptq_entry
    from eaimath.pack import pack_bits
    w = weight.detach().cpu().to(torch.bfloat16)
    out, inp = w.shape
    s = scale.detach().cpu().reshape(out, -1)
    if inp % group or s.shape != (out, inp // group):
        raise ValueError(f"incompatible AutoRound scale shape {s.shape} for {w.shape}")
    # AutoRound's full-range symmetric extension deliberately uses signed
    # scales (orienting the [-8,7] grid towards the larger extreme).
    if not bool(torch.isfinite(s).all()) or bool((s == 0).any()):
        raise ValueError("invalid learned scales")
    z = torch.as_tensor(zero).cpu().expand_as(s).round().long()
    if bool(((z < 0) | (z >= 2**bits)).any()):
        raise ValueError("invalid AutoRound zero point")
    codes = (w.float().reshape(out, -1, group) / s.float().unsqueeze(-1)
             + z.unsqueeze(-1)).round().long()
    if bool(((codes < 0) | (codes >= 2**bits)).any()):
        raise ValueError("AutoRound weight lies outside declared integer grid")
    codes = codes.reshape(out, inp).T.contiguous()
    zeros = z.T.contiguous()
    uniform = bool((zeros == zeros.flatten()[0]).all())
    entry = {
        "kind": "gptq_codes", "packed": torch.from_numpy(pack_bits(codes.numpy().astype(np.uint32), bits)),
        "scale": s.T.contiguous(), "shape": (out, inp), "code_shape": (inp, out),
        "bits": bits, "group": group, "sym": uniform, "dtype": "torch.bfloat16",
        "zero_value": int(zeros.flatten()[0]) if uniform else None,
    }
    if not uniform:
        entry.update(zero_packed=torch.from_numpy(pack_bits(zeros.numpy().astype(np.uint32), bits)),
                     zero_shape=tuple(zeros.shape))
    restored = unpack_gptq_entry(entry)
    if not torch.equal(restored, w):
        error = float((restored.float() - w.float()).abs().max())
        raise ValueError(f"learned grid is not exactly representable; max BF16 error={error}")
    return entry


def positions(prompt_length: int, response_length: int) -> list[int]:
    if prompt_length < 1 or response_length < 3:
        raise ValueError("need a nonempty prompt and at least three response tokens")
    # At these inputs the linears have actually seen the beginning, middle,
    # and final response token. Never rebase a late window to a fresh context.
    return [prompt_length, prompt_length + response_length // 2,
            prompt_length + response_length - 1]


def residual_targets(kind: str, x: torch.Tensor, teacher_y: torch.Tensor,
                     student_y: torch.Tensor, delta_weight: torch.Tensor,
                     tail: torch.Tensor, anchor: torch.Tensor):
    target = x @ delta_weight.T if kind == "local_r16" else teacher_y - student_y
    weights = torch.ones(len(x), device=x.device)
    if kind in {"tail_r16", "guard_r16"}:
        weights = torch.where(tail, 4.0, 1.0)
    if kind == "guard_r16":
        target = target.clone()
        target[anchor] = 0  # Preserve student outputs on already-correct rollouts.
        weights = weights * torch.where(anchor, 4.0, 1.0)
    if kind not in RESIDUAL_ARMS:
        raise ValueError(kind)
    return target, weights


def peft_merged_weight(base: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """PEFT 0.18 default load upcasts BF16 factors to FP32, then safe-merges.

    Scaling is one (alpha=rank). Round the computed delta to base dtype BEFORE
    addition, exactly as vanilla Linear.merge(safe_merge=True) does. Callers
    using CUDA must set float32 matmul precision to highest (no TF32).
    """
    return base + (b.float() @ a.float()).to(base.dtype)


def reduced_rank_ridge(x: torch.Tensor, target: torch.Tensor, rank: int,
                       weights: torch.Tensor | None = None, ridge: float = .01,
                       seed: int = 3501) -> tuple[torch.Tensor, torch.Tensor]:
    """min rank(D)<=r ||sqrt(w)(XD^T-T)||² + lambda ||D||².

    Use a sample-space eigendecomposition, avoiding d_in² matrices for the
    9216-wide MLP. A randomized rank-(r+8) SVD bounds work for real layers;
    tiny matrices use the exact SVD for numerical regression tests.
    Returns B[out,r], A[r,in], padded with zeros if data rank is smaller.
    """
    if x.ndim != 2 or target.ndim != 2 or len(x) != len(target) or not len(x):
        raise ValueError("invalid paired regression matrices")
    if rank < 1 or ridge <= 0:
        raise ValueError("positive rank and ridge required")
    x, target = x.float(), target.float()
    if not bool(torch.isfinite(x).all() and torch.isfinite(target).all()):
        raise ValueError("nonfinite regression field")
    w = torch.ones(len(x), device=x.device) if weights is None else weights.float()
    if w.shape != (len(x),) or not bool(torch.isfinite(w).all()) or bool((w <= 0).any()):
        raise ValueError("regression weights must be finite and positive")
    xw, yw = x * w.sqrt()[:, None], target * w.sqrt()[:, None]
    gram = xw @ xw.T
    lam = max(float(gram.diagonal().mean()) * ridge, 1e-8)
    eigenvalues, u = torch.linalg.eigh(gram)
    keep = eigenvalues > max(float(eigenvalues.max()) * 1e-6, 1e-10)
    b = torch.zeros(target.shape[1], rank, device=x.device)
    a = torch.zeros(rank, x.shape[1], device=x.device)
    if not bool(keep.any()) or not bool(target.any()):
        return b, a
    eigenvalues, u = eigenvalues[keep], u[:, keep]
    s = eigenvalues.sqrt()
    vt = (u.T @ xw) / s[:, None]
    k = (yw.T @ u) * (s / (eigenvalues + lam).sqrt())[None, :]
    q = min(rank + 8, min(k.shape))
    if min(k.shape) <= 64:
        left, sigma, right_t = torch.linalg.svd(k, full_matrices=False)
    else:
        with torch.random.fork_rng(devices=[x.device.index or 0] if x.is_cuda else []):
            torch.manual_seed(seed)
            left, sigma, right = torch.svd_lowrank(k, q=q, niter=4)
        right_t = right.T
    r = min(rank, len(sigma))
    b[:, :r] = left[:, :r] * sigma[:r].clamp_min(0).sqrt()[None, :]
    a[:r] = ((sigma[:r].clamp_min(0).sqrt()[:, None] * right_t[:r])
             / (eigenvalues + lam).sqrt()[None, :]) @ vt
    if not bool(torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ValueError("nonfinite residual factors")
    return b, a
