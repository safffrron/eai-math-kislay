"""R46: finish the tied-contender comparison, then learn verified continuations.

Training-only worked solutions never enter the deployed student's prompt.
This is outcome-filtered supervised learning, not RL or proof verification.
"""
from pathlib import Path
import hashlib
import random

from eaimath.frontier45 import PARENTS, C6_SHORT, SOURCE, eligible, residual_linear, entries
from eaimath.frontier38 import atomic_json, atomic_torch, read_rows, write_rows, sha

ROOT = Path('checkpoints/r46')
DATA = Path('data/r46')
EVIDENCE = Path('experiments/rounds/r46_verified_continuations/runtime')
PREVIOUS = Path('experiments/rounds/r45_verified_repair/runtime')
PREVIOUS_DATA = Path('data/r45')
RETAINED = {**PARENTS, 'c_short6': C6_SHORT,
    'b_r45_ce': Path('checkpoints/r45/packages/b_verified_ce/model.safetensors'),
    'c_r45_witness': Path('checkpoints/r45/packages/c_witness_jsd/model.safetensors')}
ARMS = {f'{band}_{mode}': dict(band=band, mode=mode, rank=2 if band == 'b' else 16)
        for band in PARENTS for mode in ('matched_ce', 'repair_ce')}
ARMS['c_ce256'] = dict(band='c', mode='early', rank=16)
ROSTER = tuple(RETAINED) + tuple(ARMS)
CONTEXT = 16384
PREFIX_CAP = 8192
REPAIR_TOKENS = 8192
POSITIONS = 64
STEPS = 512
EARLY_STEPS = 256
MIN_TRAIN = 64
SEED = 4601
PANELS = (('main', 'main.jsonl', 4510), ('gsm', 'gsm.jsonl', 4510),
          ('contest', 'contest.jsonl', 4510), ('contest_s4520', 'contest.jsonl', 4520))
REUSE_ALIASES = {'b': 'b', 'c': 'c', 'c_short6': 'c_winner',
                 'b_r45_ce': 'dev_b_verified_ce', 'c_r45_witness': 'dev_c_witness_jsd'}


def package_path(name):
    return RETAINED[name] if name in RETAINED else ROOT/'packages'/name/'model.safetensors'


def prefix_ids(wrong, tokenizer, cap=PREFIX_CAP):
    """Full original prompt + bounded reasoning; never append after EOS/final answer.

    The trajectory is known to fail, not necessarily this exact prefix. No
    ground-truth first-error-location claim is made.
    """
    prompt = list(wrong['prompt_token_ids'])
    tokens = list(wrong['generated_token_ids'])
    stops = {tokenizer.eos_token_id}
    for token in ('</think>', '<|im_end|>', '<|endoftext|>'):
        value = tokenizer.convert_tokens_to_ids(token)
        if value is not None and value != tokenizer.unk_token_id:
            stops.add(value)
    end = next((i for i, token in enumerate(tokens) if token in stops), len(tokens))
    # Leave room for the teacher to change the end of a short, finished attempt.
    end = min(max(0, end - min(64, end // 4)), cap - len(prompt))
    if end < 64:
        return None
    return prompt + tokens[:end]


def continuation_row(job, output_ids, eos_id):
    """Only the NEW verified teacher continuation receives CE labels."""
    completion = list(output_ids)
    if not completion or completion[-1] != eos_id:
        completion.append(eos_id)
    prefix = job['student_prefix']
    if len(prefix) + len(completion) > CONTEXT:
        return None
    return dict(example_id=job['example_id'], ids=prefix + completion,
                prompt_length=job['prompt_length'], loss_start=len(prefix))


def target_sites(row, positions=POSITIONS):
    import torch
    ids = row['ids'] if 'loss_start' in row else row['ids'][:CONTEXT]
    start = row.get('loss_start', row['prompt_length'])
    if not 0 < start < len(ids) <= CONTEXT:
        raise ValueError('Invalid supervised continuation boundary/context')
    end = len(ids) - 2
    sites = torch.cat((torch.linspace(start-1, end, max(1, positions//2)).long(),
                       torch.arange(max(start-1, end-positions//2+1), end+1))).unique()
    return ids, sites


def split_accepted(rows):
    """Question-level split, shared by matched CE/repair; no best-of-test filtering."""
    if len({r['example_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate accepted repair question')
    ordered = sorted(rows, key=lambda r: hashlib.sha256(
        (str(SEED) + ':' + r['example_id']).encode()).hexdigest())
    heldout = min(32, max(8, len(rows)//5)) if rows else 0
    return ordered[heldout:], ordered[:heldout]


def shuffled_cycle(rows, steps, seed):
    if not rows:
        raise ValueError('Empty training population')
    rng = random.Random(seed)
    order = []
    while len(order) < steps:
        block = list(range(len(rows)))
        rng.shuffle(block)
        order.extend(block)
    return order[:steps]


def reusable_summary(summary, identity, seed, n, memory, concurrency):
    """Reuse only recorded matching policy, physical identity and runtime settings."""
    runtime = summary.get('shard_runtime', [])
    return (summary.get('identity') == identity and summary.get('seed') == seed
            and summary.get('n') == n and len(runtime) == 1
            and all(r.get('gpu_memory_utilization') == memory
                    and r.get('max_num_seqs') == concurrency
                    and r.get('max_tokens') == 32000 and r.get('dtype') == 'bfloat16'
                    and r.get('vllm_version') == '0.19.1' for r in runtime))


def generations_path(key):
    import json
    receipt = EVIDENCE/key/'reuse.json'
    return Path(json.loads(receipt.read_text())['generations']) if receipt.exists() else EVIDENCE/key/'generations.jsonl'
