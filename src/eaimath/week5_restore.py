"""Offline BF16 reconstruction of Week5 and Midsem candidate formats.

No from_pretrained model weights, remote identifiers, GPU or reference cache.
Instantiate a meta-device architecture for shape/key validation, then stream
decoded tensors into standard safetensors shards. All visual state is zero.
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from .week5_container import read_container, file_sha, CEILINGS
from .pack import unpack_bits, unpack_tensor
from .embedding_predictor import predict_token_rows


def decode_entry(entry):
    kind = entry['kind']
    if kind == 'r52_delete':
        # IDs index the row-major model. A QTIP base can be column-major.
        weight = decode_entry(entry['base']).clone(memory_format=torch.contiguous_format)
        weight.view(-1)[entry['deleted'].long()] = 0
        return weight
    if kind == 'r48_qtip':
        from .qtip_decode import decode
        return decode(entry)
    if kind == 'block_adaptive_rows':
        value = torch.empty(entry['shape'], dtype=torch.bfloat16)
        widths = entry['widths'].long().repeat_interleave(entry['block'])[:entry['shape'][0]]
        covered = torch.zeros(entry['shape'][0], dtype=torch.bool)
        if len(widths) != len(covered):
            raise ValueError('Incomplete adaptive row selectors')
        for bits, part in entry['groups'].items():
            ids = (widths == int(bits)).nonzero().flatten()
            rows = decode_entry(part).bfloat16()
            if len(ids) != len(rows):
                raise ValueError('Adaptive row count mismatch')
            value.index_copy_(0, ids, rows)
            covered[ids] = True
        if not covered.all():
            raise ValueError('Uncovered adaptive rows')
        return value
    if kind == 'row_mixture':
        value = torch.cat([decode_entry(part) for part in entry['parts']], dim=0)
        if tuple(value.shape) != tuple(entry['shape']):
            raise ValueError('Row-mixture shape mismatch')
        return value
    if kind == 'learned_centroids':
        count = math.prod(entry['shape'])
        if entry['levels'] == 3:
            packed = entry['codes'].numpy().astype(np.uint16)
            codes = ((packed[:, None] // np.array([1,3,9,27,81], dtype=np.uint16)) % 3).reshape(-1)[:count]
        else:
            codes = unpack_bits(entry['codes'].numpy(), int(math.log2(entry['levels'])), count)
        indices = torch.from_numpy(codes.astype(np.int64)).reshape(-1, entry['group'])
        return entry['centers'].gather(1, indices).reshape(entry['shape']).bfloat16()
    if kind == 'centroid_residual':
        return (decode_entry(entry['base']).float() + entry['left'].float() @ entry['right'].float()).bfloat16()
    if kind == 'gptq_codes':
        # Same operation order and scale dtype as artifact.unpack_gptq_entry.
        ins, outs = entry['code_shape']
        codes = torch.from_numpy(unpack_bits(entry['packed'].numpy(), entry['bits'], ins*outs).astype(np.int16)).reshape(ins, outs)
        scales = entry['scale']
        groups = entry.get('g_idx')
        groups = (torch.arange(ins).div(entry['group'], rounding_mode='floor').clamp_max(scales.shape[0]-1)
                  if groups is None else groups.long())
        if entry.get('zero_value') is not None:
            zeros = int(entry['zero_value'])
        else:
            zero_codes = unpack_bits(entry['zero_packed'].numpy(), entry['bits'], math.prod(entry['zero_shape']))
            zeros = torch.from_numpy(zero_codes.astype(np.int16)).reshape(entry['zero_shape']).index_select(0, groups)
        return (scales.index_select(0, groups)*(codes-zeros).to(scales.dtype)).T.contiguous().bfloat16()
    if kind not in ('raw', 'quant'):
        raise ValueError(f'Unsupported selected-candidate entry: {kind}')
    return unpack_tensor(entry)


def reconstruct(checkpoint_path, output_path, *, allow_oversized_research=False, decode_workers=1, expected_target=None):
    from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForConditionalGeneration
    checkpoint_path, out = Path(checkpoint_path), Path(output_path)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f'Restore target must be empty: {out}')
    started = time.perf_counter()
    if decode_workers > 1:
        print(f'[restore] lossless decode: {decode_workers} CPU threads; unchanged tensor math', flush=True)
    payload, assets, manifest = read_container(checkpoint_path, workers=decode_workers)
    if expected_target is not None and manifest['target'] != expected_target:
        raise ValueError(f"Expected {expected_target}% package, got {manifest['target']}%")
    decoded = time.perf_counter()
    if decode_workers > 1:
        print(f'[restore] lossless decode finished in {decoded-started:.1f}s; native config/tokenizer next', flush=True)
    charged = sum(p.stat().st_size for p in checkpoint_path.rglob('*') if p.is_file() and '.cache' not in p.parts)
    if charged > CEILINGS[manifest['target']] and not allow_oversized_research:
        raise ValueError(f'Container exceeds conservative target: {charged} bytes')
    out.mkdir(parents=True, exist_ok=True)
    for name, data in assets.items():
        if Path(name).name != name or name in ('.','..'):
            raise ValueError(f'Unsafe runtime asset: {name}')
        (out/name).write_bytes(data)
    config = AutoConfig.from_pretrained(out, local_files_only=True, trust_remote_code=False)
    if 'Qwen3_5ForConditionalGeneration' not in config.architectures:
        raise ValueError('Expected multimodal Qwen3.5 architecture')
    config.dtype = torch.bfloat16
    config.get_text_config().dtype = torch.bfloat16
    with torch.device('meta'):
        model = Qwen3_5ForConditionalGeneration(config)
    model.tie_weights()
    targets = model.state_dict()
    tokenizer = AutoTokenizer.from_pretrained(out, local_files_only=True, trust_remote_code=False)
    entries = payload.get('entries', payload.get('state_dict'))
    if not entries:
        raise ValueError('No compressed model entries')
    aliases = payload['aliases']
    prediction_started = time.perf_counter()
    needs_prediction = any(v['kind'] in ('selected_embeddings', 'quant_rows', 'raw_rows') for v in entries.values())
    if decode_workers > 1 and needs_prediction:
        print('[restore] predicting omitted vocabulary rows on CPU (same FP32 arithmetic)', flush=True)
    predicted = predict_token_rows(payload['embedding_predictor'], tokenizer) if needs_prediction else None
    prediction_finished = time.perf_counter()
    if decode_workers > 1:
        print(f'[restore] vocabulary phase {prediction_finished-prediction_started:.1f}s; unpack/merge/write BF16 tensors next', flush=True)
    values, weight_map, seen = {}, {}, set()
    shard_bytes, total_bytes, shard_number = 0, 0, 0

    def flush():
        nonlocal values, shard_bytes, shard_number
        if not values:
            return
        shard_number += 1
        name = f'model-{shard_number:05d}.safetensors'
        save_file(values, str(out/name), metadata={'format':'pt'})
        weight_map.update({key:name for key in values})
        values, shard_bytes = {}, 0

    def put(name, value):
        nonlocal shard_bytes, total_bytes
        if name not in targets or tuple(value.shape) != tuple(targets[name].shape):
            raise ValueError(f'Unknown/mismatched architecture tensor: {name}')
        value = value.to(torch.bfloat16).contiguous() if value.is_floating_point() else value.contiguous()
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(f'Nonfinite restored tensor: {name}')
        size = value.numel()*value.element_size()
        if shard_bytes+size > 1_000_000_000:
            flush()
        values[name] = value
        shard_bytes += size
        total_bytes += size
        seen.add(name)

    for index, (name, entry) in enumerate(entries.items(), 1):
        if any(part in {'visual','vision','vision_tower','vision_model','mtp'} for part in name.split('.')):
            raise ValueError('Unexpected visual/mtp content in text-only compressed payload')
        if entry['kind'] == 'selected_embeddings':
            value = predicted.clone()
            value.index_copy_(0, payload['keep_ids'].long(), unpack_tensor(entry['selected']))
        elif entry['kind'] in ('quant_rows', 'raw_rows'):
            value = predicted.clone()
            selected = unpack_tensor({**entry, 'kind':'quant' if entry['kind']=='quant_rows' else 'raw'})
            value.index_copy_(0, entry['row_ids'].long(), selected)
        else:
            value = decode_entry(entry)
        extension = payload.get('input_embedding_extension')
        if extension is not None and extension['target'] == name:
            ex = extension['entry']
            value.index_copy_(0, ex['row_ids'].long(), unpack_tensor({**ex, 'kind':'quant' if ex['kind']=='quant_rows' else 'raw'}))
        put(name, value)
        if index % 50 == 0:
            print(f'[Week5 offline restore] {index}/{len(entries)} text tensors', flush=True)
    for alias, canonical in aliases.items():
        if alias not in targets or canonical not in seen:
            raise ValueError(f'Unresolved alias: {alias} -> {canonical}')
        if model.get_parameter(alias) is not model.get_parameter(canonical):
            raise ValueError(f'Artifact alias is not tied by the native configuration: {alias}')
        seen.add(alias)
    for name, expected in targets.items():
        if name in seen:
            continue
        if any(part in {'visual','vision','vision_tower','vision_model','mtp'} for part in name.split('.')):
            put(name, torch.zeros(tuple(expected.shape), dtype=expected.dtype, device='cpu'))
        else:
            raise ValueError(f'Missing text tensor: {name}; reference weights are never downloaded')
    flush()
    config.save_pretrained(out)
    (out/'model.safetensors.index.json').write_text(json.dumps(
        {'metadata':{'total_size':total_bytes}, 'weight_map':weight_map}, indent=2)+'\n')
    result = {'candidate':manifest['candidate'], 'compressed_sha256':file_sha(checkpoint_path/'model.safetensors'),
            'research_oversize_override': charged > CEILINGS[manifest['target']],
            'restored_tensors':len(weight_map), 'aliases':aliases, 'shards':shard_number,
            'dtype':'bfloat16', 'visual':'zero', 'reference_model_loaded':False,
            'output_vocabulary':'full vocabulary; no research-only token mask',
            'status':'OFFLINE_RESTORED; vLLM/accuracy test still required'}
    if decode_workers > 1:
        result['restore_timing_seconds'] = dict(lossless=decoded-started,
            vocabulary=prediction_finished-prediction_started,
            unpack_merge_write=time.perf_counter()-prediction_finished, total=time.perf_counter()-started)
        result['lossless_decode_workers'] = decode_workers
        print(f'[restore] complete in {result["restore_timing_seconds"]["total"]:.1f}s', flush=True)
    return result
