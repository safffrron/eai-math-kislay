"""R38: learned hybrid-group representations and verified prefix repair.

No CUDA imports at module import. The A codec stores actual learned centroids
and assignments; exported weights equal the BF16 forward quantizer exactly.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from functools import lru_cache
from pathlib import Path

ROUND = "r38_learned_representation"
ROOT = Path("checkpoints/r38")
DATA = Path("data/r38")
EVIDENCE = Path("experiments/rounds") / ROUND / "runtime"
SOURCE = Path("checkpoints/r14_qwen3.5_short2500")
XGDN = Path("checkpoints/r36/artifacts/x_gdn.ptz")
R34 = Path("checkpoints/r34/artifacts/mlp4_v24k.ptz")
R13 = Path("checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz")
A_CEILING = 931_982_809
B_CEILING = 1_863_965_619
FORMAT = "eaimath-learned-centroids-v1"
# Three complete model-wide sweeps, not a high-precision prefix left behind.
SCHEDULES = {"direct": [(3, 3, 8)] * 3,
             "progressive": [(16, 16, 16), (4, 4, 8), (3, 3, 8)]}
GROUP = 512


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def atomic_torch(path, value):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def read_rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(row) + "\n" for row in rows))
    tmp.replace(path)


def eligible(name, module):
    import torch
    return (isinstance(module, torch.nn.Linear) and ".layers." in name
            and not re.search(r"visual|mtp|in_proj_[ab](?:\.|$)", name))


def levels_for(name, profile):
    return profile[0] if ".mlp." in name else profile[1] if "linear_attn" in name else profile[2]


def language(model):
    for name, module in model.named_modules():
        if hasattr(module, "layers") and hasattr(module, "embed_tokens") and hasattr(module, "rotary_emb"):
            return module
    raise ValueError("native Qwen language decoder not found")


def set_module(model, name, module):
    parent, _, key = name.rpartition(".")
    setattr(model.get_submodule(parent) if parent else model, key, module)


@lru_cache(maxsize=1)
def _ste_ops():
    """Exact forward values; express surrogate gradients without cancellation."""
    import torch

    class RoundCodebook(torch.autograd.Function):
        @staticmethod
        def forward(ctx, centers, gradient_scale):
            ctx.gradient_scale = gradient_scale
            return centers.bfloat16().float()

        @staticmethod
        def backward(ctx, grad):
            return grad * ctx.gradient_scale, None

    class SelectCodebook(torch.autograd.Function):
        @staticmethod
        def forward(ctx, master, selected):
            return selected.clone()

        @staticmethod
        def backward(ctx, grad):
            return grad, grad

    return RoundCodebook, SelectCodebook


def make_qlinear(linear, levels, group=GROUP, master=None, centers=None):
    import torch
    import torch.nn.functional as F
    RoundCodebook, SelectCodebook = _ste_ops()

    class LearnedLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.in_features, self.out_features = linear.in_features, linear.out_features
            self.shape = tuple(linear.weight.shape)
            self.group = math.gcd(group, self.in_features)
            self.levels = levels
            w = (linear.weight.detach() if master is None else master).float().to(linear.weight.device)
            self.master = torch.nn.Parameter(w.clone())
            x = w.reshape(-1, self.group)
            if centers is None:
                # Lloyd updates are only initialization, not the training objective.
                grid = torch.linspace(-1, 1, levels, device=w.device)
                c = x.std(-1, keepdim=True).clamp_min(1e-7) * 2 * grid
                with torch.no_grad():
                    for _ in range(8):
                        codes = nearest(x, c)
                        sums = torch.zeros_like(c).scatter_add_(1, codes, x)
                        counts = torch.zeros_like(c).scatter_add_(1, codes, torch.ones_like(x))
                        c = torch.where(counts > 0, sums / counts.clamp_min(1), c)
            else:
                c = centers.to(w.device).float()
            self.centers = torch.nn.Parameter(c)
            self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().clone())

        def quantized(self):
            x = self.master.reshape(-1, self.group)
            # Charge and simulate the same BF16 codebook. Scale centroid gradients
            # to avoid giving each shared value GROUP times the weight step.
            c = RoundCodebook.apply(self.centers, 1 / math.sqrt(self.group))
            with torch.no_grad():
                code = nearest(x, c)
            q = c.gather(1, code)
            return SelectCodebook.apply(x, q).reshape(self.shape).bfloat16()

        def forward(self, x):
            return F.linear(x, self.quantized().to(x.dtype), self.bias)

        def entry(self):
            from eaimath.pack import pack_bits
            from eaimath.a_promotion import _pack_trits
            with torch.no_grad():
                c = self.centers.detach().bfloat16().cpu()
                x = self.master.detach().float().cpu().reshape(-1, self.group)
                code = nearest(x, c.float()).byte().numpy().reshape(-1)
                packed = (_pack_trits(code) if self.levels == 3 else
                          torch.from_numpy(pack_bits(code, int(math.log2(self.levels))).copy()))
            return {"kind": "learned_centroids", "shape": self.shape, "group": self.group,
                    "levels": self.levels, "codes": packed, "centers": c}

    return LearnedLinear()


def nearest(x, c, *, max_chunk_elements=1 << 20):
    """Exact nearest centers with bounded scratch, including full-size QAT.

    Previously this avoided a weights-times-levels tensor but still held several
    full weight-sized temporaries; torch.where duplicated the int64 assignment
    buffer (180 MiB for a Qwen MLP matrix). Chunk independent groups and retain
    the original strict-less-than, first-center tie rule and arithmetic dtype.
    """
    import torch
    if max_chunk_elements < 1:
        raise ValueError('max_chunk_elements must be positive')
    codes = torch.empty_like(x, dtype=torch.long)
    groups = max(1, max_chunk_elements // max(1, x.shape[1]))
    for start in range(0, x.shape[0], groups):
        values, centers = x[start:start+groups], c[start:start+groups]
        selected = codes[start:start+groups]
        selected.zero_()
        best = (values - centers[:, :1]).abs()
        for i in range(1, centers.shape[1]):
            distance = (values - centers[:, i:i+1]).abs()
            selected.masked_fill_(distance < best, i)
            torch.minimum(best, distance, out=best)
    return codes


def unpack_entry(entry):
    import torch
    from eaimath.pack import unpack_bits, unpack_tensor
    from eaimath.a_promotion import _unpack_trits
    if entry["kind"] != "learned_centroids":
        return unpack_tensor(entry)
    count = math.prod(entry["shape"])
    packed = entry["codes"].numpy()
    codes = (_unpack_trits(entry["codes"], count).numpy() if entry["levels"] == 3
             else unpack_bits(packed, int(math.log2(entry["levels"])), count))
    codes = torch.from_numpy(codes.astype("int64")).reshape(-1, entry["group"])
    return entry["centers"].gather(1, codes).reshape(entry["shape"]).bfloat16()


def make_centroid_linear(linear, entry):
    """End-to-end codebook-only pass: assignments fixed after full-weight learning."""
    import torch
    import torch.nn.functional as F
    from eaimath.pack import unpack_bits
    from eaimath.a_promotion import _unpack_trits
    RoundCodebook, _ = _ste_ops()

    class CentroidLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.in_features, self.out_features = linear.in_features, linear.out_features
            self.entry_template = entry
            count = math.prod(entry["shape"])
            if entry["levels"] == 3:
                code = _unpack_trits(entry["codes"], count).byte()
            else:
                code = torch.from_numpy(unpack_bits(entry["codes"].numpy(), int(math.log2(entry["levels"])), count).astype("uint8"))
            self.register_buffer("codes", code.reshape(-1, entry["group"]).to(linear.weight.device))
            self.centers = torch.nn.Parameter(entry["centers"].float().to(linear.weight.device))
            self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().clone())

        def forward(self, x):
            c = RoundCodebook.apply(self.centers, 1.)
            weight = c.gather(1, self.codes.long()).reshape(self.out_features, self.in_features).to(x.dtype)
            return F.linear(x, weight, self.bias)

        def entry(self):
            return {**self.entry_template, "centers": self.centers.detach().bfloat16().cpu()}

    return CentroidLinear()


def recursive_bytes(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(recursive_bytes(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return sum(recursive_bytes(v) for v in value)
    return 0


def cpu_tree(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, tuple):
        return tuple(cpu_tree(x) for x in value)
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    return value


def device_tree(value, device):
    import torch
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(device_tree(x, device) for x in value)
    if isinstance(value, dict):
        return {k: device_tree(v, device) for k, v in value.items()}
    return value


class CaptureDone(Exception):
    pass


def capture_group(model, ids, start, stop, targets=True):
    """Native no-cache forward gives masks/rotary kwargs; no invented GDN API."""
    import torch
    layers = language(model).layers
    record = {"kwargs": [], "targets": []}
    handles = []

    def pre(index):
        def hook(module, args, kwargs):
            if index == start:
                record["input"] = cpu_tree(args[0])
                if not targets:
                    raise CaptureDone()
            record["kwargs"].append(cpu_tree(kwargs))
        return hook

    def post(index):
        def hook(module, args, output):
            record["targets"].append(cpu_tree(output))
            if index + 1 == stop:
                raise CaptureDone()
        return hook

    try:
        for i in range(start, stop):
            handles.append(layers[i].register_forward_pre_hook(pre(i), with_kwargs=True))
            handles.append(layers[i].register_forward_hook(post(i)))
        with torch.no_grad():
            try:
                model(input_ids=ids[None], use_cache=False)
            except CaptureDone:
                pass
    finally:
        for h in handles:
            h.remove()
    if "input" not in record or (targets and len(record["targets"]) != stop-start):
        raise RuntimeError("incomplete native hybrid-group capture")
    return record


def group_loss(layers, record, device):
    import torch
    x = record["student_input"].to(device)
    losses = []
    for i, layer in enumerate(layers):
        x = layer(x, **device_tree(record["kwargs"][i], device))
        target = record["targets"][i].to(device).float()
        # Targets retain every layer boundary; the last has double weight.
        losses.append((x.float() - target).square().mean() / target.square().mean().clamp_min(1e-6))
    return (sum(losses) + losses[-1]) / (len(losses) + 1)
