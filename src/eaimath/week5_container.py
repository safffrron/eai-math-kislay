"""Lossless, transparently charged Week-5 staging container. No model downloads.

All tensors, decoding metadata and runtime assets are uint8 tensors in a flat
safetensors file, so the TA's unmodified size helper charges every payload byte.
Byte shuffling and entropy coding change storage only, never model values.
"""
from __future__ import annotations

import hashlib
import json
import lzma
import math
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

FORMAT = "eaimath-week5-lossless-v1"
# Conservative rounded-down ceilings, including the complete HF directory.
CEILINGS = {10: 864_000_000, 20: 1_728_000_000, 40: 3_456_000_000}
DTYPES = {str(v).removeprefix('torch.'): v for v in (
    torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
    torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.bool)}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def raw_tensor(tensor):
    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def shuffle(data, width):
    return np.frombuffer(data, dtype=np.uint8).reshape(-1, width).T.copy().tobytes()


def unshuffle(data, width):
    return np.frombuffer(data, dtype=np.uint8).reshape(width, -1).T.copy().tobytes()


def encode_bytes(raw, width=1, effort='balanced'):
    """Choose an exact codec per stream; no lossy fallback if size is too big."""
    best, descriptor = raw, {'codec': 'raw', 'shuffle': 1}
    variants = [(1, raw)]
    if width > 1 and raw:
        variants.append((width, shuffle(raw, width)))
    for byte_width, data in variants:
        choices = [('zlib', zlib.compress(data, 6))]
        if effort == 'balanced' and len(data) >= 1024:
            choices.append(('lzma', lzma.compress(data, preset=4)))
        for codec, encoded in choices:
            if len(encoded) < len(best):
                best, descriptor = encoded, {'codec': codec, 'shuffle': byte_width}
    return best, {**descriptor, 'bytes': len(raw), 'sha256': digest(raw)}


def decode_bytes(encoded, descriptor):
    codec = descriptor['codec']
    if codec == 'raw':
        raw = encoded
    elif codec == 'zlib':
        raw = zlib.decompress(encoded)
    elif codec == 'lzma':
        raw = lzma.decompress(encoded)
    else:
        raise ValueError(f'Unknown codec: {codec}')
    if descriptor['shuffle'] != 1:
        raw = unshuffle(raw, descriptor['shuffle'])
    if len(raw) != descriptor['bytes'] or digest(raw) != descriptor['sha256']:
        raise ValueError('Lossless stream integrity check failed')
    return raw


def tensor_from_bytes(raw, dtype, shape):
    dt = DTYPES[dtype]
    if math.prod(shape) * torch.empty((), dtype=dt).element_size() != len(raw):
        raise ValueError('Tensor shape/byte count mismatch')
    if not raw:
        return torch.empty(shape, dtype=dt)
    return torch.frombuffer(bytearray(raw), dtype=dt).reshape(shape).clone()


def write_container(payload, assets, destination, *, target, candidate, effort='balanced', reuse_from=None):
    """Write to a fresh staging directory and verify every restored stream."""
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f'Refusing to replace staged files: {destination}')
    destination.mkdir(parents=True, exist_ok=True)
    streams, descriptors = {}, {}
    raw_bytes = 0
    reused_streams = 0
    cache = {}
    # Optional speedup for additive experiments. Existing encoded streams are
    # copied INTO the new file, never referenced externally. The ordinary full
    # decode/assert_exact below still verifies the complete standalone package.
    if reuse_from is not None:
        with safe_open(str(Path(reuse_from)/'model.safetensors'), framework='pt', device='cpu') as old:
            previous = json.loads(zlib.decompress(raw_tensor(old.get_tensor('text_payload.manifest'))))
            if previous['format'] != FORMAT:
                raise ValueError('Cannot reuse a different container format')
            cache = {(d['sha256'], d['bytes']): (old.get_tensor(k), d)
                     for k,d in previous['streams'].items()}

    def add(raw, width=1):
        nonlocal raw_bytes, reused_streams
        key = f'text_payload.{len(streams):06d}'
        cached = cache.get((digest(raw), len(raw))) if cache else None
        if cached is not None:
            streams[key], desc = cached[0].clone(), cached[1]
            reused_streams += 1
        else:
            encoded, desc = encode_bytes(raw, width, effort)
            if decode_bytes(encoded, desc) != raw:
                raise ValueError('Codec self-check failed')
            streams[key] = torch.from_numpy(np.frombuffer(encoded, dtype=np.uint8).copy())
        descriptors[key] = desc
        raw_bytes += len(raw)
        if len(streams) % 50 == 0:
            print(f'[Week5 {candidate}] {len(streams)} streams; raw {raw_bytes/1e6:.1f} MB; '
                  f'packed {sum(x.numel() for x in streams.values())/1e6:.1f} MB', flush=True)
        return key

    def flatten(value):
        if torch.is_tensor(value):
            key = add(raw_tensor(value), value.element_size())
            return {'type': 'tensor', 'stream': key, 'dtype': str(value.dtype).removeprefix('torch.'),
                    'shape': list(value.shape)}
        if isinstance(value, dict):
            if not all(isinstance(k, str) for k in value):
                raise TypeError('Only string mapping keys are supported')
            return {'type': 'dict', 'items': [[k, flatten(v)] for k, v in sorted(value.items())]}
        if isinstance(value, (list, tuple)):
            return {'type': 'tuple' if isinstance(value, tuple) else 'list',
                    'items': [flatten(v) for v in value]}
        if value is None or isinstance(value, (str, bool, int, float)):
            return {'type': 'scalar', 'value': value}
        raise TypeError(f'Unsupported metadata: {type(value)}')

    tree = flatten(payload)
    asset_refs = {}
    for name, data in sorted(assets.items()):
        if Path(name).name != name or name in ('.', '..'):
            raise ValueError(f'Invalid runtime asset name: {name}')
        asset_refs[name] = add(data)
    manifest = {'format': FORMAT, 'target': target, 'candidate': candidate,
                'tree': tree, 'streams': descriptors, 'assets': asset_refs}
    raw_manifest = json.dumps(manifest, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    streams['text_payload.manifest'] = torch.from_numpy(
        np.frombuffer(zlib.compress(raw_manifest, 9), dtype=np.uint8).copy())
    path = destination/'model.safetensors'
    partial = destination/'model.safetensors.partial'
    save_file(streams, str(partial), metadata={'format': FORMAT})
    partial.replace(path)
    measured = sum(t.numel() for t in streams.values())
    # Full read after serialization: all tree metadata/tensors/assets, not a sample.
    restored, restored_assets, reopened = read_container(destination)
    assert_exact(payload, restored)
    if restored_assets != assets or reopened['candidate'] != candidate:
        raise ValueError('Container roundtrip changed assets/identity')
    physical = path.stat().st_size
    return {'candidate': candidate, 'target': target, 'container_format': FORMAT,
            'raw_stream_bytes': raw_bytes, 'ta_tensor_bytes': measured,
            'physical_bytes': physical, 'conservative_ceiling': CEILINGS[target],
            'margin_bytes': CEILINGS[target]-physical,
            'size_frac': measured/(8.0585*1024**3), 'sha256': file_sha(path),
            'exact_roundtrip': True, 'reused_encoded_streams': reused_streams,
            'status': 'SIZE_PASS' if physical <= CEILINGS[target] else 'SIZE_REJECTED'}


def _parallel_streams(keys, decode, workers):
    """Decode independent lossless streams with bounded lookahead, in order.

    Only byte decompression/hashing runs in the threads. Tensor construction
    and all floating-point model reconstruction retain their original order.
    """
    keys = iter(keys)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        def submit():
            key = next(keys, None)
            if key is not None:
                pending.append((key, pool.submit(decode, key)))
        for _ in range(workers):
            submit()
        try:
            while pending:
                key, future = pending.popleft()
                yield key, future.result()
                submit()
        finally:
            for _, future in pending:
                future.cancel()


def read_container(directory, *, workers=1):
    if not isinstance(workers, int) or workers < 1 or workers > 16:
        raise ValueError('Lossless decode workers must be an integer from1 to16')
    path = Path(directory)/'model.safetensors'
    with safe_open(str(path), framework='pt', device='cpu') as f:
        manifest = json.loads(zlib.decompress(raw_tensor(f.get_tensor('text_payload.manifest'))))
        if manifest['format'] != FORMAT:
            raise ValueError('Wrong Week5 container version')
        expected = set(manifest['streams']) | {'text_payload.manifest'}
        if expected != set(f.keys()):
            raise ValueError('Unaccounted or missing streams')

        # Keep safe_open access on the calling thread. Views retain the mapped
        # storage until all workers have finished; only raw bytes enter codecs.
        encoded = {key:f.get_tensor(key) for key in manifest['streams']} if workers > 1 else None
        def decode(key):
            if encoded is not None:
                raw = encoded[key].numpy().tobytes()
                return decode_bytes(raw, manifest['streams'][key])
            return decode_bytes(raw_tensor(f.get_tensor(key)), manifest['streams'][key])

        def stream_keys(node):
            if node['type'] == 'tensor':
                yield node['stream']
            elif node['type'] == 'dict':
                for _, value in node['items']:
                    yield from stream_keys(value)
            elif node['type'] in ('list', 'tuple'):
                for value in node['items']:
                    yield from stream_keys(value)

        def keys():
            yield from stream_keys(manifest['tree'])
            yield from manifest['assets'].values()

        parallel = _parallel_streams(keys(), decode, workers) if workers > 1 else None
        def stream(key):
            if parallel is None:
                return decode(key)
            actual, raw = next(parallel)
            if actual != key:
                raise ValueError('Lossless decode order changed')
            return raw

        def inflate(node):
            kind = node['type']
            if kind == 'tensor':
                return tensor_from_bytes(stream(node['stream']), node['dtype'], node['shape'])
            if kind == 'dict':
                return {k: inflate(v) for k, v in node['items']}
            if kind in ('list', 'tuple'):
                values = [inflate(v) for v in node['items']]
                return tuple(values) if kind == 'tuple' else values
            if kind == 'scalar':
                return node['value']
            raise ValueError(f'Invalid metadata node {kind}')

        with closing(parallel) if parallel is not None else nullcontext():
            payload = inflate(manifest['tree'])
            assets = {name: stream(key) for name, key in manifest['assets'].items()}
    return payload, assets, manifest


def assert_exact(original, restored):
    if torch.is_tensor(original):
        if not torch.is_tensor(restored) or original.dtype != restored.dtype or original.shape != restored.shape:
            raise ValueError('Tensor type/shape changed')
        if raw_tensor(original) != raw_tensor(restored):
            raise ValueError('Tensor bits changed')
    elif isinstance(original, dict):
        if set(original) != set(restored):
            raise ValueError('Mapping keys changed')
        for key in original:
            assert_exact(original[key], restored[key])
    elif isinstance(original, (list, tuple)):
        if type(original) != type(restored) or len(original) != len(restored):
            raise ValueError('Sequence changed')
        for x, y in zip(original, restored):
            assert_exact(x, y)
    elif original != restored:
        raise ValueError('Metadata changed')
