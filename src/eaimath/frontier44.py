"""Post-midterm recovery: charged residuals on deployed student prefixes.

Frozen compression, new prefix distribution and loss controls. Not a faithful
replication of OPD/OnlineQAT or a claim of algorithmic novelty.
"""
from pathlib import Path
import hashlib
import json
import math

from eaimath.frontier38 import SOURCE, atomic_json, atomic_torch, read_rows, write_rows, sha

ROOT = Path('checkpoints/r44')
DATA = Path('data/r44')
EVIDENCE = Path('experiments/rounds/r44_prefix_recovery/runtime')
PARENTS = {
    'a': Path('checkpoints/r43/packages/a_hidden/model.safetensors'),
    'b': Path('checkpoints/r43/packages/b_tile/model.safetensors'),
    'c': Path('checkpoints/midsem/packages/c_r18_tail/model.safetensors'),
}
TARGETS = {'a': 10, 'b': 20, 'c': 40}
RANKS = {'a': 4, 'b': 2, 'c': 16}
MODES = ('offline_jsd', 'static_jsd', 'refresh_jsd', 'refresh_rkl')
ARMS = {f'{band}_{mode}': dict(band=band, mode=mode, rank=RANKS[band])
        for band in PARENTS for mode in MODES}
PASSES = 2
STEPS = 512
CONTEXT = 8192
POSITIONS = 128
SEED = 4401


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def entries(payload):
    result = payload.get('entries', payload.get('state_dict'))
    if not result:
        raise ValueError('No compressed entries')
    return result


def eligible(name, module):
    import torch
    return (isinstance(module, torch.nn.Linear) and '.layers.' in name
            and not any(x in name for x in ('visual', 'mtp', 'in_proj_a', 'in_proj_b')))


def residual_linear(linear, rank):
    """Merged-weight forward, not ordinary output-space LoRA.

    BF16 factors and BF16(base + L@R) are the exact decoder convention.
    FP32 masters/Adam states are training-only, never used by evaluation.
    """
    import torch
    import torch.nn.functional as F

    class Round(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            return value.bfloat16()

        @staticmethod
        def backward(ctx, grad):
            return grad.float()

    class Residual(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer('base', linear.weight.detach().clone().bfloat16())
            self.register_buffer('bias', None if linear.bias is None else linear.bias.detach().clone())
            self.left = torch.nn.Parameter(torch.zeros(linear.out_features, rank,
                                                       device=self.base.device, dtype=torch.float32))
            self.right = torch.nn.Parameter(torch.empty(rank, linear.in_features,
                                                        device=self.base.device, dtype=torch.float32))
            torch.nn.init.kaiming_uniform_(self.right, a=math.sqrt(5))

        def effective(self):
            return Round.apply(self.base.float() + Round.apply(self.left).float() @ Round.apply(self.right).float())

        def forward(self, x):
            return F.linear(x, self.effective().to(x.dtype), self.bias)

        def factors(self):
            return dict(left=self.left.detach().bfloat16().cpu(),
                        right=self.right.detach().bfloat16().cpu())

    return Residual()


def divergence(logits, teacher_logits, mode):
    """Exact full-vocabulary JSD or reverse KL on selected prefix positions.

    Reverse KL is differentiable over the full distribution; it is NOT the
    sampled policy-gradient estimator used in OnlineQAT. No outcome reward.
    """
    import torch
    import torch.nn.functional as F
    logp = logits.float().log_softmax(-1)
    logq = teacher_logits.detach().float().log_softmax(-1)
    p, q = logp.exp(), logq.exp()
    if mode.endswith('rkl'):
        return (p * (logp - logq)).sum(-1).mean()
    logm = torch.logaddexp(logp, logq) - math.log(2)
    return .5 * (F.kl_div(logm, p, reduction='batchmean') +
                 F.kl_div(logm, q, reduction='batchmean'))


def prefix_view(row, step, context=CONTEXT, positions=POSITIONS):
    """Rotate prefix endpoints across the trainable first8k; never relabel errors.

    The full prompt is retained. Late32k prefixes remain untrained and are
    explicitly counted, not presented as full-horizon online learning.
    """
    import torch
    maximum = min(len(row['ids']), context)
    prompt = row['prompt_length']
    if maximum <= prompt + 1:
        raise ValueError('No completion positions in training context')
    # Alternate half/full available prefix; include prompt's final next-token site.
    end = maximum if step % 2 else max(prompt + 2, prompt + (maximum-prompt)//2)
    pos = torch.linspace(prompt-1, end-2, min(positions, end-prompt)).long().unique()
    return row['ids'][:end], pos


def assemble_rollouts(examples, generated):
    expected = {r['example_id']: r for r in examples}
    if len(expected) != len(examples) or len(generated) != len(expected):
        raise ValueError('Duplicate or incomplete rollout population')
    if {r['example_id'] for r in generated} != set(expected):
        raise ValueError('Rollout IDs differ from training IDs')
    output = []
    for row in generated:
        prompt, completion = row['prompt_token_ids'], row['generated_token_ids']
        if not prompt or not completion or not all(type(x) is int for x in prompt+completion):
            raise ValueError('Missing exact integer token IDs')
        src = expected[row['example_id']]
        output.append(dict(example_id=row['example_id'], problem=src['problem'], answer=src['answer'],
                           ids=prompt+completion, prompt_length=len(prompt),
                           rollout_correct=bool(row['correct']), rollout_finished=bool(row['finished'])))
    return sorted(output, key=lambda r: r['example_id'])


def package_path(name):
    return PARENTS[name] if name in PARENTS else ROOT/'packages'/name/'model.safetensors'


def arm_name(arm, phase):
    return f'{arm}_p{phase}'
