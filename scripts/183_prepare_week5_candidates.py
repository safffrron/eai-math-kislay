#!/usr/bin/env python3
"""Stage exact A-longKD/B-AutoRound contenders. CPU only; never uploads/deletes.

This is a candidate eligibility/restore preparation step, not a complete
submission or a promise of TA accuracy. Run before building the final publish
bundle because physical candidates live on Pandu, not on the development Mac.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
from eaimath.artifact import load_artifact
from eaimath.week5_container import write_container, file_sha, digest

CANDIDATES = {
    'a_long_kd': (10, Path('checkpoints/r39/artifacts/a_long_kd.pt')),
    'b_ar200': (20, Path('checkpoints/r35/artifacts/ar_200.ptz')),
}
A_SHA = '6a3b5dd4c5e4cce80278c63b6fc92bae41a1152b3cd5ae0b25ff7592b9d9b8d1'
ASSETS = ('config.json', 'tokenizer.json', 'tokenizer_config.json',
          'special_tokens_map.json', 'added_tokens.json', 'vocab.json', 'merges.txt',
          'chat_template.jinja', 'preprocessor_config.json', 'processor_config.json')


def runtime_assets(source):
    assets = {name: (source/name).read_bytes() for name in ASSETS if (source/name).is_file()}
    for required in ('config.json', 'tokenizer.json', 'tokenizer_config.json'):
        if required not in assets:
            raise FileNotFoundError(source/required)
    config = json.loads(assets['config.json'])
    if 'Qwen3_5ForConditionalGeneration' not in config.get('architectures', []):
        raise ValueError('Runtime source must be the full Qwen3.5 conditional-generation architecture')
    if config.get('quantization_config'):
        raise ValueError('Expected dense runtime configuration, not an inference quantization config')
    generation = json.loads((source/'generation_config.json').read_text()) if (source/'generation_config.json').is_file() else {}
    # No private output mask, artificial token-limit inflation or prompt rewrite.
    generation = {k: generation[k] for k in ('bos_token_id','eos_token_id','pad_token_id') if k in generation}
    generation.update(do_sample=True, temperature=1., top_p=.95, top_k=20, max_new_tokens=32000)
    assets['generation_config.json'] = json.dumps(generation, indent=2).encode()
    return assets


def deploy_payload(payload, name):
    # Training logs/provenance are evidence, not decoder inputs. Keep all learned
    # state and side information. No numerical tensors or token IDs are removed.
    fields = ('format', 'entries', 'state_dict', 'aliases', 'keep_ids',
              'embedding_predictor', 'input_embedding_extension')
    result = {k: payload[k] for k in fields if k in payload}
    if 'aliases' not in result or 'embedding_predictor' not in result:
        raise ValueError(f'Incomplete deployment payload for {name}')
    if name == 'a_long_kd' and result['format'] != 'eaimath-centroid-residual-v1':
        raise ValueError('Unexpected A candidate format')
    if name == 'b_ar200':
        if result['format'] != 'eaimath-r09-v1' or payload.get('source', {}).get('r35_arm') != 'ar_200':
            raise ValueError('B input is not the retained AutoRound-200 candidate')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidates', nargs='+', choices=list(CANDIDATES), default=list(CANDIDATES))
    p.add_argument('--runtime-source', type=Path, default=Path('checkpoints/r14_qwen3.5_short2500'))
    p.add_argument('--output', type=Path, default=Path('checkpoints/week05-staging'))
    p.add_argument('--evidence', type=Path, default=Path('experiments/weekly/week05/runtime/preparation.json'))
    p.add_argument('--effort', choices=('balanced','fast'), default='balanced')
    p.add_argument('--restore-fit', action='store_true', help='Also reconstruct size-passing containers offline on CPU; no GPU or uploads')
    args = p.parse_args()
    torch.set_num_threads(8)
    # Resolve the entire selected roster before starting the long CPU packing.
    missing = [str(CANDIDATES[n][1]) for n in args.candidates if not CANDIDATES[n][1].is_file()]
    if missing:
        raise FileNotFoundError('Retained candidate missing; no substitute selected:\n'+'\n'.join(missing))
    assets = runtime_assets(args.runtime_source)
    asset_hash = digest(json.dumps({k:digest(v) for k,v in sorted(assets.items())}, sort_keys=True).encode())
    reports = {}
    started = time.time()
    for name in args.candidates:
        target, source = CANDIDATES[name]
        source_sha = file_sha(source)
        if name == 'a_long_kd' and source_sha != A_SHA:
            raise ValueError('A long-KD hash differs from the recorded Round39 best candidate')
        path = args.output/name
        report_path = path.with_suffix('.json')
        if path.exists() and any(path.iterdir()):
            if not report_path.is_file():
                raise FileExistsError(f'Unverified previous staging output: {path}; leave it intact and use --output with a new path')
            previous = json.loads(report_path.read_text())
            if previous['source_sha256'] != source_sha or previous['effort'] != args.effort or previous.get('runtime_asset_sha256') != asset_hash:
                raise ValueError(f'Staging contract changed: {name}; use a fresh --output path')
            if file_sha(path/'model.safetensors') != previous['sha256']:
                raise ValueError(f'Staged container changed: {name}')
            reports[name] = previous
            print(f'[Week5] retained verified staging {name}: {previous["status"]}', flush=True)
            continue
        print(f'[Week5] {name}: reading {source}; lossless CPU repacking begins', flush=True)
        loaded = (torch.load(source, map_location='cpu', weights_only=True) if target == 10 else load_artifact(source))
        payload = deploy_payload(loaded, name)
        del loaded
        report = write_container(payload, assets, path, target=target, candidate=name, effort=args.effort)
        report.update(source=str(source), source_sha256=source_sha, effort=args.effort, runtime_asset_sha256=asset_hash,
                      elapsed_seconds=round(time.time()-started, 1),
                      submission_status='NOT_UPLOADED; pending native offline restore and TA-policy evaluation')
        report_path.write_text(json.dumps(report, indent=2)+'\n')
        reports[name] = report
        print(json.dumps(report, indent=2), flush=True)
        del payload
    args.evidence.parent.mkdir(parents=True, exist_ok=True)
    args.evidence.write_text(json.dumps(reports, indent=2)+'\n')
    if args.restore_fit:
        for name, report in reports.items():
            if report['status'] != 'SIZE_PASS':
                continue
            restored = args.output/'restores'/name
            restore_report = args.evidence.parent/(name+'_restore.json')
            previous = json.loads(restore_report.read_text()) if restore_report.is_file() else {}
            index = restored/'model.safetensors.index.json'
            if previous.get('compressed_sha256') == report['sha256'] and index.is_file():
                weights = set(json.loads(index.read_text())['weight_map'].values())
                if weights and all((restored/f).is_file() for f in weights):
                    report['offline_restore'] = previous
                    continue
            print(f'[Week5] restoring size-passing {name} offline on CPU', flush=True)
            subprocess.run([sys.executable, str(Path(__file__).with_name('184_restore_week5_candidate.py')),
                '--checkpoint_path', str(args.output/name), '--output_path', str(restored),
                '--report', str(restore_report)], check=True)
            report['offline_restore'] = json.loads(restore_report.read_text())
            args.evidence.write_text(json.dumps(reports, indent=2)+'\n')
        args.evidence.write_text(json.dumps(reports, indent=2)+'\n')
    print('\nWEEK 5 CANDIDATE PREPARATION', flush=True)
    print(json.dumps(reports, indent=2), flush=True)
    print('No GPU used. No original artifact changed. No upload performed.', flush=True)
    if any(r['status'] != 'SIZE_PASS' for r in reports.values()):
        print('SIZE REJECTION: do not upload the oversized candidate. No lossy fallback was applied.', flush=True)


if __name__ == '__main__':
    main()
