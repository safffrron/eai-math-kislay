"""Compare complete local Hugging Face restores, independent of shard header order."""
import argparse
import hashlib
import json
import struct
from pathlib import Path


def tensors(directory):
    mapping = json.loads((directory/'model.safetensors.index.json').read_text())['weight_map']
    found = {}
    for name in sorted(set(mapping.values())):
        if Path(name).name != name:
            raise ValueError(f'Unsafe shard name: {name}')
        with (directory/name).open('rb') as f:
            header_size, = struct.unpack('<Q', f.read(8))
            header = json.loads(f.read(header_size))
            for key, meta in header.items():
                if key == '__metadata__':
                    continue
                if mapping.get(key) != name or key in found:
                    raise ValueError(f'Unexpected or repeated tensor: {key}')
                start, end = meta['data_offsets']
                if start < 0 or end < start:
                    raise ValueError(f'Invalid bounds: {key}')
                f.seek(8 + header_size + start)
                digest = hashlib.sha256()
                remaining = end - start
                while remaining:
                    data = f.read(min(remaining, 4 << 20))
                    if not data:
                        raise ValueError(f'Truncated shard: {key}')
                    digest.update(data)
                    remaining -= len(data)
                found[key] = (meta['dtype'], meta['shape'], digest.hexdigest())
    if not found or set(mapping) != set(found):
        raise ValueError('Missing indexed tensors')
    return found


def compare(reference, new):
    a, b = tensors(reference), tensors(new)
    different = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    if different:
        raise ValueError(f'{len(different)} tensor mismatches; first: {different[:4]}')
    files = ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'generation_config.json',
             'preprocessor_config.json', 'video_preprocessor_config.json', 'chat_template.jinja']
    for name in files:
        left, right = reference / name, new / name
        if not left.exists() and not right.exists() and name == 'video_preprocessor_config.json':
            continue
        if left.read_bytes() != right.read_bytes():
            raise ValueError(f'Runtime asset mismatch: {name}')
    print(f'PASS: {len(a)} identical tensors (keys, dtype, shape, SHA-256) and matching runtime assets.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('new', type=Path)
    args = parser.parse_args()
    compare(args.reference, args.new)
