"""R49: spend real byte headroom, then recover fixed-code channel gains.

No old recipe is modified. R48 bodies are reusable numerical representations,
not external references in the new standalone package. Learning is our native
diagonal-recovery experiment, NOT a reproduction of QTIP's full tuning pipeline.
"""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

from . import frontier48 as old
from .frontier38 import atomic_json, atomic_torch as atomic_torch, read_rows, write_rows, sha
from .frontier39 import script

ROOT = Path('checkpoints/r49')
DATA = Path('data/r49')
EVIDENCE = Path('experiments/rounds/r49_precision_recovery/runtime')
SOURCE = old.SOURCE
VERSION = 1
SEED = 4510
TRAIN_SEED = 4901
CONTEXT = 6144
STEPS = 256
ACCUM = 4
POSITIONS = 128
PANELS = ('main', 'gsm', 'contest', 'contest_s4520')
SETUP_RECEIPT = Path('.work/r49/setup-pass.json')

# Four precision interventions are ablations, not four new algorithms.
ARMS = {
    'b_qtip_out4': dict(band='b', method='splice', parent='qtip_b', donor='qtip_c', selector='gdn_out'),
    'b_qtip_attn4': dict(band='b', method='splice', parent='qtip_b', donor='qtip_c', selector='attention'),
    'b_qtip_out_attn4': dict(band='b', method='splice', parent='qtip_b', donor='qtip_c', selector='out_attention'),
    'b_qtip_down4': dict(band='b', method='splice', parent='qtip_b', donor='qtip_c', selector='down'),
    'c_qtip_mlp6': dict(band='c', method='splice', parent='qtip_c', donor='hqq_c_w6e4', selector='mlp'),
    'c_qtip_gdn6': dict(band='c', method='splice', parent='qtip_c', donor='hqq_c_w6e4', selector='gdn'),
    'c_hqq6_embed8': dict(band='c', method='embedding', parent='hqq_c_w6e4', embed=8),
    'c_gptaq_gdn8_e8': dict(band='c', method='gptaq', bits=4, group=128, embed=8, protect='gdn'),
    'c_gptaq_mlp8_e8': dict(band='c', method='gptaq', bits=4, group=128, embed=8, protect='mlp'),
    'a_qtip_down2_out3': dict(band='a', method='a_upgrade', parent='qtip_a_mlp1_gdn2', selector='down'),
    'a_qtip_gate2_out3': dict(band='a', method='a_upgrade', parent='qtip_a_mlp1_gdn2', selector='gate'),
}
for name, band, parent, objective in (
    ('b_qtip_gain_kd', 'b', 'qtip_b', 'kd'),
    ('b_qtip_gain_ce', 'b', 'qtip_b', 'ce'),
    ('c_qtip_gain_kd', 'c', 'qtip_c', 'kd'),
    ('a_down_gain_kd', 'a', 'a_qtip_down2_out3', 'kd'),
    ('a_gate_gain_kd', 'a', 'a_qtip_gate2_out3', 'kd'),
):
    ARMS[name] = dict(band=band, method='gain', parent=parent, objective=objective)

CONTROLS = {
    'control_a_r44': old.CONTROLS['control_a_r44'],
    'control_b_tile': old.CONTROLS['control_b_tile'],
    'control_c_uniform6': old.CONTROLS['control_c_uniform6'],
    **{n: old.ROOT/'packages'/n for n in ('qtip_b', 'qtip_c', 'hqq_c_w6e4', 'gptaq_c')},
}
BASELINES = dict(a='control_a_r44', b='qtip_b', c='control_c_uniform6')
TARGETS = dict(a=10, b=20, c=40)


def band(name):
    if name in ARMS:
        return ARMS[name]['band']
    return 'a' if name == 'control_a_r44' else ('b' if name in ('control_b_tile', 'qtip_b') else 'c')


def package(name):
    if name in ARMS:
        return ROOT/'packages'/name
    return CONTROLS.get(name, old.ROOT/'packages'/name)


def selects(key, selector):
    role = old.tensor_role(key)
    out = role == 'gdn' and key.endswith('.out_proj.weight')
    return {
        'gdn_out': out, 'attention': role == 'attention',
        'out_attention': out or role == 'attention', 'gdn': role == 'gdn',
        'mlp': role == 'mlp', 'down': role == 'mlp' and key.endswith('.down_proj.weight'),
        'gate': role == 'mlp' and key.endswith('.gate_proj.weight'),
    }[selector]


def gptaq_config(recipe):
    from gptqmodel import GPTQConfig
    from gptqmodel.quantization import config
    pattern = (r'.*\.linear_attn\.(in_proj_qkv|in_proj_z|out_proj)$'
               if recipe['protect'] == 'gdn' else r'.*\.mlp\.(gate_proj|up_proj|down_proj)$')
    result = GPTQConfig(bits=4, group_size=128, sym=True, desc_act=True,
        act_group_aware=False, device='cuda:0', dynamic={pattern: {'bits': 8}},
        **old.gptaq_kwargs(GPTQConfig, config))
    prefix = 'model.language_model.layers.0.'
    for suffix, expected in (
        ('linear_attn.in_proj_qkv', 8 if recipe['protect'] == 'gdn' else 4),
        ('mlp.down_proj', 8 if recipe['protect'] == 'mlp' else 4),
        ('self_attn.q_proj', 4), ('linear_attn.in_proj_a', 4),
    ):
        if result.dynamic_get(prefix+suffix, 'bits', 4) != expected:
            raise ValueError('Native GPTAQ dynamic bit selector did not apply: '+suffix)
    if result.gptaq is None or result.gptaq.alpha != .25:
        raise ValueError('Asymmetric-calibration option was lost')
    return result


def decode_entry(entry):
    from .week5_restore import decode_entry as legacy
    if entry['kind'] == 'r49_gain':
        return effective_weight(decode_entry(entry['base']), entry['log_in'], entry['log_out'])
    if entry['kind'] == 'r48_upstream':
        return old.decode_upstream(entry)
    if entry['kind'] == 'r48_qtip':
        from .trellis48 import decode
        return decode(entry)
    return legacy(entry)


def effective_weight(weight, log_in, log_out):
    # Same FP32 multiplication order and final BF16 cast in learning and export.
    return ((weight.float()*log_in.float().clamp(-.2, .2).exp()[None, :]) *
            log_out.float().clamp(-.2, .2).exp()[:, None]).bfloat16()


def gain_linear(linear):
    import torch
    import torch.nn.functional as F
    class Gain(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer('base', linear.weight.detach())
            self.register_buffer('bias', None if linear.bias is None else linear.bias.detach())
            self.log_in = torch.nn.Parameter(torch.zeros(linear.in_features, device=self.base.device))
            self.log_out = torch.nn.Parameter(torch.zeros(linear.out_features, device=self.base.device))
        def forward(self, x):
            return F.linear(x, effective_weight(self.base, self.log_in, self.log_out).to(x.dtype), self.bias)
    return Gain()


def restore(package_path, destination):
    from . import week5_restore as legacy
    original = legacy.decode_entry
    def extended(entry):
        if entry['kind'] == 'r49_gain':
            return effective_weight(extended(entry['base']), entry['log_in'], entry['log_out'])
        if entry['kind'] == 'r48_upstream':
            return old.decode_upstream(entry)
        if entry['kind'] == 'r48_qtip':
            from .trellis48 import decode
            return decode(entry)
        return original(entry)
    legacy.decode_entry = extended
    try:
        return legacy.reconstruct(package_path, destination, decode_workers=4)
    finally:
        legacy.decode_entry = original


def evaluation_module():
    """Reuse tested batch/token policy without changing R48 module globals/files."""
    module = script('251_eval_round48')
    module.f = SimpleNamespace(ROOT=ROOT, DATA=DATA, EVIDENCE=EVIDENCE, VERSION=VERSION,
        SEED=SEED, restore=restore, sha=sha, atomic_json=atomic_json,
        write_rows=write_rows, read_rows=read_rows)
    return module


def screen_pass(summary):
    return summary['n'] == 32 and summary['correct'] >= 2 and summary['parse'] >= .5


def panel_directory(name, panel):
    path = EVIDENCE/(name+'_'+panel)
    ref = path/'reuse.json'
    if ref.exists():
        saved = json.loads(ref.read_text())
        source = Path(saved['source'])
        if sha(source/'summary.json') != saved['summary_sha256']:
            raise ValueError('Referenced R48 summary changed')
        return source
    return path


def summary(name, panel):
    path = panel_directory(name, panel)/'summary.json'
    return json.loads(path.read_text()) if path.exists() else None


@contextmanager
def locked(name):
    path = ROOT/'locks'/(name+'.lock')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('[R49] waiting for shared build '+name, flush=True)
            fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def publish(name, payload, assets, details, reuse=None):
    from .week5_container import write_container
    dest = package(name)
    if dest.exists():
        raise FileExistsError('Refusing to overwrite a committed package: '+str(dest))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.package-', dir=dest.parent) as tmp:
        ready = Path(tmp)/'ready'
        report = write_container(payload, assets, ready, target=TARGETS[band(name)],
            candidate=name, effort='fast', reuse_from=reuse)
        report.update(details)
        atomic_json(ready/'r49-build.json', report)
        os.rename(ready, dest)
    atomic_json(EVIDENCE/('build_'+name+'.json'), report)
    print(f'[R49 {name}] {report["status"]}; {report["physical_bytes"]:,} bytes; '
          f'margin {report["margin_bytes"]:,}', flush=True)
    return report


def build_receipt(name):
    path = package(name)/'r49-build.json'
    if not path.exists():
        return None
    report = json.loads(path.read_text())
    if report['recipe'] != ARMS[name] or report['version'] != VERSION:
        raise ValueError('Committed recipe changed: '+name)
    if (package(name)/'model.safetensors').stat().st_size != report['physical_bytes']:
        raise ValueError('Committed package length changed: '+name)
    atomic_json(EVIDENCE/('build_'+name+'.json'), report)
    return report


def code_identity():
    import importlib.metadata as md
    files = ['src/eaimath/frontier49.py'] + [str(p) for p in sorted(Path('scripts').glob('2[56][0-9]_*round49*.py'))]
    return dict(files={p: sha(p) for p in files},
        versions={n: md.version(n) for n in ('torch', 'transformers', 'vllm', 'gptqmodel')})


def require_setup():
    if not SETUP_RECEIPT.exists() or json.loads(SETUP_RECEIPT.read_text()) != code_identity():
        raise SystemExit('Run ./scripts/setup_round49.sh first; no data scan or GPU work started.')
