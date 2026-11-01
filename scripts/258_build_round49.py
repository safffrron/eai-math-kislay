#!/usr/bin/env python3
"""Standalone exact-code splices, two new mixed GPTAQ builds, bounded A upgrades."""
import argparse
import gc
import json
import shutil
import time
from types import SimpleNamespace
import torch
from eaimath import frontier49 as f
from eaimath.pack import pack_tensor
from eaimath.week5_container import read_container


def source_weight(key):
    from safetensors import safe_open
    for path in f.old.resolve_safetensor_files(f.SOURCE):
        with safe_open(path, framework='pt', device='cpu') as handle:
            if key in handle.keys():
                return handle.get_tensor(key)
    raise KeyError(key)


def native(name, recipe):
    # Run the successful R48 native calibration/export machinery in an isolated
    # facade. Its source and numerical implementation are unchanged.
    facade = dict(vars(f.old))
    facade.update(ROOT=f.ROOT, DATA=f.DATA, EVIDENCE=f.EVIDENCE, ARMS=f.ARMS,
                  gptq_config=f.gptaq_config)
    worker = f.script('250_build_round48')
    worker.f = SimpleNamespace(**facade)
    worker.main(name)
    report = json.loads((f.EVIDENCE/('build_'+name+'.json')).read_text())
    payload, _, _ = read_container(f.package(name), workers=4)
    counts = {}
    for key, entry in payload['entries'].items():
        role = f.old.tensor_role(key)
        if role not in ('gdn', 'mlp', 'attention'):
            continue
        expected = 8 if role == recipe['protect'] else 4
        if entry.get('bits') != expected:
            raise ValueError(f'Actual native code width mismatch: {key}: {entry.get("bits")} != {expected}')
        counts[role] = counts.get(role, 0)+1
    if sum(counts.values()) != 200:
        raise ValueError('Native mixed-width coverage is incomplete')
    report.update(version=f.VERSION, recipe=recipe, actual_bits_verified=counts)
    f.atomic_json(f.package(name)/'r49-build.json', report)
    f.atomic_json(f.EVIDENCE/('build_'+name+'.json'), report)
    # Only new, exact-export-backed R49 caches. Never old research artifacts.
    for path in (f.ROOT/'parts'/name, f.ROOT/'native'/name):
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
    return report


def build(name):
    recipe = f.ARMS[name]
    if recipe['method'] == 'gain':
        raise ValueError('Use259_train_round49.py for learned recovery')
    with f.locked(name):
        completed = f.build_receipt(name)
        if completed:
            print('[R49 build] reused '+name, flush=True)
            return completed
        torch.set_num_threads(8)
        if recipe['method'] == 'gptaq':
            return native(name, recipe)
        start = time.monotonic()
        parent = f.package(recipe['parent'])
        payload, assets, _ = read_container(parent, workers=4)
        entries = payload['entries']
        changes, diagnostics = [], []
        if recipe['method'] == 'splice':
            donor_path = f.package(recipe['donor'])
            donor, _, _ = read_container(donor_path, workers=4)
            if payload['contract']['source'] != donor['contract']['source']:
                raise ValueError('Splice sources are not the same learned checkpoint')
            for key in entries:
                if f.selects(key, recipe['selector']):
                    if entries[key]['shape'] != donor['entries'][key]['shape']:
                        raise ValueError('Donor shape mismatch: '+key)
                    entries[key] = donor['entries'][key]; changes.append(key)
            del donor
        elif recipe['method'] == 'embedding':
            for key in entries:
                if f.old.tensor_role(key) == 'embed':
                    entries[key] = pack_tensor(source_weight(key), bits=recipe['embed'], group_size=128)
                    changes.append(key)
        else:
            # Reuse full R48 native Hessians and L16 packing for ONLY32 MLPs.
            # out_proj2->3 entries are exact copies from the successful B model.
            from eaimath.trellis48 import quantize
            from safetensors import safe_open
            donor, _, _ = read_container(f.package('qtip_b'), workers=4)
            selected = [key for key in entries if f.selects(key, recipe['selector'])]
            source_keys = []
            for source_file in f.old.resolve_safetensor_files(f.SOURCE):
                with safe_open(source_file, framework='pt', device='cpu') as handle:
                    source_keys += [k for k in sorted(handle.keys()) if f.old.tensor_role(k) != 'excluded']
            for i, key in enumerate(selected, 1):
                part = f.ROOT/'parts'/name/(f.old.fingerprint(key)+'.pt')
                if part.exists():
                    saved = torch.load(part, map_location='cpu', weights_only=False)
                    if saved['key'] != key:
                        raise ValueError('Wrong cached upgraded tensor')
                else:
                    hpath = f.old.ROOT/'hessians/short2500'/(f.old.fingerprint(key)+'.pt')
                    hessian = torch.load(hpath, map_location='cpu', weights_only=True)
                    # Preserve parent basis signs: infer the upstream per-tensor
                    # seed from source traversal, rather than change it silently.
                    entry, report = quantize(source_weight(key), hessian, 2, 16,
                                             4801+source_keys.index(key)+1, 'cuda:0')
                    saved = dict(key=key, entry=entry, report=report)
                    f.atomic_torch(part, saved)
                entries[key] = saved['entry']; diagnostics.append(saved['report']); changes.append(key)
                print(f'[R49 {name}] upgraded {i}/{len(selected)} MLP projections on GPU', flush=True)
            for key in entries:
                if f.selects(key, 'gdn_out'):
                    entries[key] = donor['entries'][key]; changes.append(key)
            del donor
        if not changes:
            raise ValueError('Treatment changed no matrices')
        payload = dict(payload, format='eaimath-r49-precision-v1', r49_recipe=recipe)
        report = f.publish(name, payload, assets, dict(version=f.VERSION, recipe=recipe,
            parent=str(parent), parent_sha256=f.sha(parent/'model.safetensors'),
            changed_tensors=changes, diagnostics=diagnostics,
            elapsed_seconds=time.monotonic()-start), reuse=parent)
        del payload, entries
        gc.collect()
        parts = f.ROOT/'parts'/name
        if parts.is_dir() and not parts.is_symlink():
            shutil.rmtree(parts)
        return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name', choices=f.ARMS)
    build(p.parse_args().name)
