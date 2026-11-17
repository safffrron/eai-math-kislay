"""Actual ANS storage for unbounded integer quantizers; no entropy-only budget.

The decoder needs only constriction 0.4.2, numpy and torch, never author repos.
All symbols/probabilities/scalers are carried inside the charged package.
"""
import math
import numpy as np
import torch

CODEC_VERSION = 'constriction-0.4.2-categorical-imperfect'


def encode_integers(values):
    import constriction
    x = values.detach().cpu().numpy()
    if not np.isfinite(x).all() or not np.equal(x, np.rint(x)).all():
        raise ValueError('Entropy codec requires finite integers')
    if x.min() < -2**31 or x.max() >= 2**31:
        raise ValueError('Integer alphabet exceeds portable int32; never clip silently')
    # NumPy 2 returns an inverse with the input shape; constriction requires a
    # rank-1 symbol stream. Use explicit C order on both NumPy 1 and 2, keeping
    # the original tensor shape only in metadata. This preserves existing bytes.
    flat = np.ascontiguousarray(x, dtype=np.int32).reshape(-1)
    symbols, inverse, counts = np.unique(flat, return_inverse=True, return_counts=True)
    probs = (counts / counts.sum()).astype(np.float64)
    if len(symbols) == 1:
        words = np.empty(0, dtype=np.uint32)
    else:
        model = constriction.stream.model.Categorical(probs, perfect=False)
        coder = constriction.stream.stack.AnsCoder()
        coder.encode_reverse(np.ascontiguousarray(inverse.reshape(-1), dtype=np.int32), model)
        words = coder.get_compressed()
    entry = dict(codec=CODEC_VERSION, shape=list(x.shape),
        symbols=torch.from_numpy(symbols), probabilities=torch.from_numpy(probs),
        words=torch.from_numpy(words.view(np.uint8).copy()))
    if not torch.equal(decode_integers(entry), torch.from_numpy(x.astype(np.int32))):
        raise ValueError('ANS integer roundtrip failed')
    return entry


def decode_integers(entry):
    import constriction
    if entry['codec'] != CODEC_VERSION:
        raise ValueError('Unsupported ANS stream')
    symbols = entry['symbols'].cpu().numpy()
    n = math.prod(entry['shape'])
    if len(symbols) == 1:
        x = np.full(n, symbols[0], dtype=np.int32)
    else:
        model = constriction.stream.model.Categorical(entry['probabilities'].cpu().numpy(), perfect=False)
        words = entry['words'].cpu().numpy().view(np.uint32).copy()
        coder = constriction.stream.stack.AnsCoder(words)
        x = symbols[coder.decode(model, n)]
        if not coder.is_empty():
            raise ValueError('ANS has unexpected trailing state')
    return torch.from_numpy(x.copy()).reshape(entry['shape'])


def decode(entry):
    z = decode_integers(entry['integers']).float()
    if entry['kind'] == 'r52_water':
        # Exact operation order of author's portable dequantize_zsic.
        live = (entry['t'].float()[:, None] * (z * entry['alpha'].float()[None, :])) * entry['g'].float()[None, :]
        value = torch.zeros(entry['shape'], dtype=torch.float32)
        value[:, entry['live_columns'].long()] = live
        return value.bfloat16()
    if entry['kind'] == 'r52_hptq':
        scales = entry['scales'].float().repeat_interleave(entry['group'], dim=1)
        return (z * scales).bfloat16()
    raise ValueError('Unknown entropy quantizer')


def tensor_bytes(value):
    if isinstance(value, torch.Tensor): return value.numel() * value.element_size()
    if isinstance(value, dict): return sum(tensor_bytes(v) for v in value.values())
    if isinstance(value, (list, tuple)): return sum(tensor_bytes(v) for v in value)
    return 0


@torch.no_grad()
def water_fit(weight, h, rate, *, student_h=None, cross=None):
    from .vendor52 import numerical, PINS
    author = numerical('water')
    cfg = author.ZSICConfig(target_rate_bits=float(rate), binary_search=weight.is_cuda,
        qronos=student_h is not None, percdamp=.01, dead_dim_threshold=.001,
        rate_control_active=True)
    _, loss, estimated, frame = author.compress_zsic(weight.float(), cfg=cfg, Sig_X=h,
        Sig_X_for_dead=h, Sig_hX=student_h, Sig_X_hX=cross)
    live = torch.ones(weight.shape[1], dtype=torch.bool)
    live[frame['dead_indices']] = False
    entry = dict(kind='r52_water', shape=list(weight.shape), integers=encode_integers(frame['Z']),
        alpha=frame['alpha_base'].detach().float().cpu(),
        t=frame['t_vec'].detach().float().cpu(), g=frame['g_vec'].detach().float().cpu(),
        live_columns=live.nonzero().flatten().int())
    expected = author.dequantize_zsic(frame['Z'].cpu(), frame['alpha'].cpu(),
        alpha_base=entry['alpha'], apply_tgamma=True, t_vec=entry['t'], g_vec=entry['g'],
        dtype=torch.bfloat16, dead_indices=frame['dead_indices'], n_original=weight.shape[1])
    if not torch.equal(decode(entry), expected): raise ValueError('Author WaterSIC decoder differs')
    return entry, dict(upstream=PINS['water'][1], target_rate=rate, estimated_rate=estimated,
        author_objective=loss, actual_tensor_bytes=tensor_bytes(entry), qronos=student_h is not None,
        decoder='author FP32 rescaler order then BF16; all scalers stored FP32',
        scope='Author WaterSIC core; native block-prefix covariance adapter; no attention-weighted joint-epsilon search or residual compensation')


@torch.no_grad()
def hptq_fit(weight, h, rate):
    """Author entropy-selected scale + unbounded GPTQ/Babai error cancellation.

ANS substitutes for Huffman storage; this is the HPTQ-style all_e variant,
not SSQR or the author's full CLI. Avoid its final unconditional int16 cast.
"""
    from .vendor52 import numerical, PINS
    author = numerical('babai')
    util = author.HessianUtil(); util.hessian = h.clone().float()
    util.invert(order='act', damp_ratio=.01)
    w = weight.float()
    scale, zero, _ = author.get_quantization_grid(w, weight.shape[1], rate,
        quant_use_entropy_mode='all_e', quant_symmetric=True, quant_dtype=torch.float32,
        quant_use_mse=False)
    q, _ = author.gptq_loop(weight=w.T[util.perm].contiguous(), hessian_inv=util.hessian_inv.contiguous(),
        scale=scale.T[util.perm].contiguous(), qzero=zero.T[util.perm].contiguous(), maxq=None,
        dtype=torch.float32, gptq_block_size=128, debug_mode=not weight.is_cuda)
    codes = q.T[:, util.perm_inv].contiguous()
    entry = dict(kind='r52_hptq', shape=list(weight.shape), integers=encode_integers(codes),
        scales=scale[:, :1].cpu().float(), group=weight.shape[1])
    # Author graph caches are per shape; don't accumulate a whole model's GPU graphs.
    import gptq_triton.gptq_loop as core
    if hasattr(core.gptq_loop_graph, 'graph_info'): core.gptq_loop_graph.graph_info.clear()
    return entry, dict(upstream=PINS['babai'][1], target_rate=rate,
        actual_tensor_bytes=tensor_bytes(entry), scope='all_e unclipped GPTQ-Babai; ANS storage; no SSQR')
