"""Portable reproduction using the measured training/quantization implementations.

No model downloads from model_name. Decompression is independent of this file.
Frozen calibration files are explicit training inputs, never decoder inputs.
"""
import copy
import gc
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def load_script(name):
    path = HERE/'training'/f'{name}.py'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def invoke(module, argv):
    old = sys.argv
    try:
        sys.argv = [module.__file__, *map(str, argv)]
        module.main()
    finally:
        sys.argv = old
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def adaptive_payload(raw):
    """Preserve each packed code/scale/selector; change only its container schema."""
    from eaimath.adaptive_artifact import _load_entry
    if raw['format'] != 'eaimath-block-adaptive-c-v1':
        raise ValueError('Expected physical block-adaptive artifact')
    tensors = raw['state_dict']; entries = {}
    for name, meta in raw['entries'].items():
        if meta['kind'] == 'tensor':
            entries[name] = _load_entry(meta['entry'], tensors)
        elif meta['kind'] == 'adaptive_rows':
            entries[name] = dict(kind='block_adaptive_rows', shape=meta['shape'], block=meta['block'],
                widths=tensors[meta['selector_key']],
                groups={bits: _load_entry(part['entry'], tensors) for bits, part in meta['groups'].items()})
        else:
            raise ValueError(meta['kind'])
    return dict(format='eaimath-midsem-block-adaptive-v1', entries=entries, aliases=raw['aliases'])


def train_a(source, data, work, device):
    import torch
    # Shared predictor/IDs are explicit frozen compression calibration state.
    shared = torch.load(data/'shared.pt', map_location='cpu', weights_only=True)
    for filename, arm, round_name in (
        ('162_learn_round38_a', 'direct', 'r38'),
        ('170_train_round39_a', 'long_kd', 'r39'),
        ('178_train_round40_a', 'diverse_answer', 'r40'),
        ('195_train_round41', 'a_hidden8', 'r41'),
    ):
        module = load_script(filename)
        module.SOURCE = source; module.ROOT = work/round_name
        module.DATA = data/round_name; module.EVIDENCE = work/'reports'/round_name
        module.ROOT.mkdir(parents=True, exist_ok=True)
        if round_name == 'r38':
            torch.save(shared, module.ROOT/'shared.pt')
            argv = [arm, '--steps', 512, '--length', 1536, '--device', device]
        elif round_name == 'r39':
            module.A_PARENT = work/'r38/artifacts/a_direct.pt'
            argv = [arm, '--steps', 1024, '--device', device]
        elif round_name == 'r40':
            module.A_PARENT = work/'r39/artifacts/a_long_kd.pt'
            argv = [arm, '--steps', 2048, '--device', device]
        else:
            module.A_PARENT = work/'r40/artifacts/a_diverse_answer.pt'
            argv = [arm, '--device', device]
        invoke(module, argv)
    return torch.load(work/'r41/artifacts/a_hidden8.pt', map_location='cpu', weights_only=True)


def train_b(source, data, work, device):
    from compression import legacy_b
    from eaimath.artifact import load_artifact
    from eaimath.frontier42 import mixed_rows
    # Same GPTQ sources, AutoRound treatment and GDN-only graft as R34--36.
    low = load_artifact(legacy_b.build_gptq(source, work, data/'traces.jsonl', 'm3l4a8e8', 'm16l16a8e8', 30000))
    high = load_artifact(legacy_b.build_gptq(source, work, data/'traces.jsonl', 'm4l4a8e4', 'm16l16a8e4', 24000))
    tuned = copy.deepcopy(high)
    module = load_script('140_build_round35'); module.SOURCE = source; module.CALIBRATION = data/'r35/gold.jsonl'
    module.rounding(tuned, 'ar_200', device)
    for name in high['state_dict']:
        if '.linear_attn.' in name and high['state_dict'][name].get('kind') == 'gptq_codes':
            high['state_dict'][name] = tuned['state_dict'][name]
    # Freeze the 1313 selected tiles, never retune on evaluator samples.
    chosen = json.loads((HERE/'b-selection.json').read_text())
    mapping = {}
    for row in chosen:
        mapping.setdefault(row['name'], set()).add(row['tile'])
    for name, indices in mapping.items():
        high['state_dict'][name] = mixed_rows(high['state_dict'][name], low['state_dict'][name], indices)
    return high


def train_c(source, data, work, device):
    import torch
    sensitivity = work/'sensitivity.pt'; base = work/'base-allocation'
    allocation = work/'tail-allocation'; artifact = work/'c_r18_tail.pt'; fisher = work/'tail-fisher.pt'
    invoke(load_script('30_capture_sensitivity'), ['--model', source, '--traces', data/'traces.jsonl',
        '--num-samples', 96, '--max-length', 4096, '--seed', 1501, '--position-region', 'sequence',
        '--completion-window', 512, '--device', device, '--out', sensitivity])
    invoke(load_script('33_build_block_adaptive_c'), ['--model', source, '--sensitivity-cache', sensitivity,
        '--objective', 'activation', '--budget', 3350000000, '--row-block', 64, '--group-size', 128,
        '--device', device, '--report-only', '--out', base])
    invoke(load_script('51_capture_fisher_sensitivity'), ['--model', source, '--traces', data/'traces.jsonl',
        '--num-samples', 32, '--max-length', 1024, '--seed', 1801, '--loss-region', 'tail',
        '--tail-tokens', 128, '--device', device, '--out', fisher])
    invoke(load_script('33_build_block_adaptive_c'), ['--model', source, '--sensitivity-cache', fisher,
        '--objective', 'fisher', '--budget', 3359000000, '--row-block', 64, '--group-size', 128,
        '--base-allocation', base/'block_adaptive_report.json', '--device', device, '--report-only', '--out', allocation])
    invoke(load_script('36_pack_block_adaptive_c'), ['--model', source, '--allocation-report',
        allocation/'block_adaptive_report.json', '--scale-normalization', 'none', '--out', artifact])
    return torch.load(artifact, map_location='cpu', weights_only=True)


def run(args):
    sys.path.insert(0, str(HERE/'vendor'))
    import torch
    from eaimath.week5_container import write_container, read_container
    from eaimath.week5_restore import decode_entry
    from compression.assets import runtime_assets
    torch.set_num_threads(8)
    selection = json.loads((HERE.parent/'selection.json').read_text())
    target = selection['target']; source = args.checkpoint_path.resolve(); out = args.output_path.resolve()
    if not source.is_dir() or not (source/'config.json').is_file():
        raise ValueError('checkpoint_path must be a local multimodal Qwen3.5 BF16 directory')
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    if args.learned_artifact:
        learned = args.learned_artifact.resolve()
        raw = (read_container(learned)[0] if learned.is_dir() else
               torch.load(learned, map_location='cpu', weights_only=True))
    else:
        data = args.calibration_dir.resolve()
        required = ['traces.jsonl'] if not args.prepared_source or target in (20, 40) else []
        if target == 10:
            required += ['shared.pt', 'r38/a_train512.jsonl', 'r38/a_val64.jsonl', 'r38/manifest.json',
                         'r39/a_train.jsonl', 'r39/a_val.jsonl', 'r39/manifest.json',
                         'r40/a_train.jsonl', 'r40/a_val.jsonl', 'r40/manifest.json',
                         'r41/a_train.jsonl', 'r41/a_val.jsonl', 'r41/manifest.json']
        if target == 20: required += ['r35/gold.jsonl']
        for name in required:
            if not (data/name).is_file(): raise FileNotFoundError(data/name)
        work = (args.work_dir or out.with_name(out.name+'-training')).resolve()
        if work.exists() and any(work.iterdir()): raise FileExistsError('Use an empty reproduction work_dir')
        work.mkdir(parents=True, exist_ok=True)
        if not args.prepared_source:
            short = work/'short2500'
            invoke(load_script('09_brevity_sft'), ['--model', source, '--traces', data/'traces.jsonl', '--out', short,
                '--epochs', 1, '--batch-size', 1, '--grad-accum', 16, '--lr', 5e-5, '--lora-rank', 16,
                '--lora-alpha', 32, '--max-length', 4096, '--max-trace-tokens', 2500, '--seed', 6013, '--device', args.device])
            source = short
        raw = {10: train_a, 20: train_b, 40: train_c}[target](source, data, work, args.device)
    if target == 40 and raw.get('format') == 'eaimath-block-adaptive-c-v1':
        payload = adaptive_payload(raw)
        # All text weights must match the old decoder, not just container bytes.
        from eaimath.adaptive_artifact import unpack_block_adaptive_state
        original = unpack_block_adaptive_state(raw)
        for name, entry in payload['entries'].items():
            if not torch.equal(original[name].view(torch.int16), decode_entry(entry).view(torch.int16)):
                raise ValueError(f'C decoder changed BF16 values: {name}')
        del original
        if args.learned_artifact and args.learned_artifact.is_file():
            from eaimath.week5_container import file_sha
            payload['source_artifact_sha256'] = file_sha(args.learned_artifact)
        print('C schema conversion PASS: all decoded BF16 text weights exactly preserved.', flush=True)
    else:
        payload = {k: raw[k] for k in ('format', 'entries', 'state_dict', 'aliases', 'keep_ids',
                   'embedding_predictor', 'input_embedding_extension', 'source_artifact_sha256') if k in raw}
    report = write_container(payload, runtime_assets(source), out, target=target, candidate=selection['candidate'])
    report['mode'] = 'packaging_only' if args.learned_artifact else 'full_reproduction'
    report['official_verified'] = False
    out.with_name(out.name+'-compression-report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
    if report['status'] != 'SIZE_PASS': raise RuntimeError('Actual package exceeds target; do not upload')
