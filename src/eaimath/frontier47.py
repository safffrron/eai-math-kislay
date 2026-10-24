"""R47: numeric outcome policy gradients versus matched canonical-solution CE.

Three refreshes of the actual packaged policy; no teacher-witness prompts,
length rewards, new quantizer, or claim to invent RL. Evaluation stays frozen.
"""
from pathlib import Path
from fractions import Fraction
import hashlib
import random
import re

from eaimath.frontier46 import SOURCE, PARENTS as OLD_PARENTS, C6_SHORT, eligible, residual_linear, entries
from eaimath.frontier38 import atomic_json, atomic_torch, read_rows, write_rows, sha

ROOT = Path('checkpoints/r47')
DATA = Path('data/r47')
EVIDENCE = Path('experiments/rounds/r47_outcome_learning/runtime')
PREVIOUS = Path('experiments/rounds/r46_verified_continuations/runtime')
PREVIOUS_DATA = Path('data/r45')
WAVES = 3
POOL = 768
GROUP = 4
SELECT = 256
MIN_GROUPS = 16
CONTEXT = 16384
OUTPUT = 15360
POSITIONS = 256
SEED = 4701
PARENTS = {'b':OLD_PARENTS['b'],'c':C6_SHORT}
ARMS = {f'{b}_{mode}':dict(band=b, mode=mode, rank=2 if b=='b' else 16)
        for b in PARENTS for mode in ('ce','rl')}
RETAINED = {**PARENTS, 'c_r18':OLD_PARENTS['c'],
    'b_matched_ce':Path('checkpoints/r46/packages/b_matched_ce/model.safetensors'),
    'c_r45_witness':Path('checkpoints/r45/packages/c_witness_jsd/model.safetensors')}
PANELS = (('main','main.jsonl',4510),('gsm','gsm.jsonl',4510),
          ('contest','contest.jsonl',4510),('contest_s4520','contest.jsonl',4520),
          ('fresh','fresh.jsonl',4710))


def candidate(arm, wave):
    return f'{arm}_w{wave}'


def package_path(name):
    return RETAINED[name] if name in RETAINED else ROOT/'packages'/name/'model.safetensors'


def number(value):
    """Deliberately narrow exact rational parser, NOT generic math equivalence.

    Reject units, sets, equations, constructions, percentages and ambiguous
    comma tuples. No rounding tolerance: training sources use exact answers.
    """
    if not isinstance(value,str) or len(value)>128:
        return None
    s=value.strip().strip('$').strip().replace('−','-')
    s=s.replace('\\dfrac','\\frac').replace('\\tfrac','\\frac')
    m=re.fullmatch(r'([+-]?)\\frac\{([+-]?\d+)\}\{([+-]?\d+)\}',s)
    if m:
        s=f'{(-1 if m[1]=="-" else 1)*int(m[2])}/{m[3]}'
    if re.fullmatch(r'[+-]?\d{1,3}(,\d{3})+(\.\d+)?',s):
        s=s.replace(',','')
    if not re.fullmatch(r'[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:/[+-]?\d+)?',s):
        return None
    try:
        numerator,sep,denominator=s.partition('/')
        a=Fraction(numerator)/(Fraction(denominator) if sep else 1)
        return a if abs(a)<10**15 else None
    except (ValueError,ZeroDivisionError):
        return None


def reward(text, answer):
    from eaimath.answers import extract_boxed
    # Only a single final boxed number, after thinking. Never a matching
    # incidental number within reasoning or multiple candidate answers.
    final=text.rsplit('</think>',1)[-1].strip()
    if final.count('\\boxed') != 1 or not final.endswith('}'):
        return 0
    result=number(extract_boxed(final))
    gold=number(answer)
    return int(gold is not None and result is not None and result==gold)


def advantages(rewards):
    if len(rewards)<2:
        raise ValueError('RLOO needs at least two independent samples')
    return [(len(rewards)*r-sum(rewards))/(len(rewards)-1) for r in rewards]


def sites(row, seed, positions=None):
    """Unbiased uniform completion-token sample; refreshed per training visit.

    No tail overweighting and no truncated correct solution labels.
    """
    import torch
    count=POSITIONS if positions is None else positions
    ids=row['ids']; start=row['prompt_length']
    if not 0<start<len(ids)<=CONTEXT:
        raise ValueError('Invalid full-context completion')
    pool=range(start-1,len(ids)-1)
    chosen=sorted(random.Random(seed).sample(pool,min(count,len(pool))))
    return torch.tensor(chosen,dtype=torch.long)


def policy_loss(new, old, reference, advantage, clip=.2, beta=.02):
    """Clipped, token-mean RLOO surrogate + sampled log-ratio-square anchor.

    The anchor is a trust penalty, NOT an unbiased full-distribution KL.
    Uniformly sampled positions estimate a length-normalized token objective,
    not the exact sequence-return REINFORCE sum. No brevity bonus is given.
    """
    import torch
    delta=new-old
    ratio=delta.clamp(-20,20).exp()
    pg=-torch.minimum(ratio*advantage,ratio.clamp(1-clip,1+clip)*advantage).mean()
    trust=(new-reference).square().mean()
    return pg+beta*trust,dict(pg=float(pg.detach()),trust=float(trust.detach()),
        clip_fraction=float((abs(ratio.detach()-1)>clip).float().mean()),
        log_ratio_abs=float(delta.detach().abs().mean()))


def normalized(problem):
    return re.sub(r'[^a-z0-9]','',problem.lower())


def fingerprint(value):
    return hashlib.sha256(value.encode()).hexdigest()


def selected_groups(rows):
    complete=[r for r in rows if len(r['samples'])==GROUP and all(s['finished'] for s in r['samples'])]
    mixed=[r for r in complete if 0<sum(s['reward'] for s in r['samples'])<GROUP]
    # Source balance where available; do not preferentially select short answers.
    pools={s:sorted([r for r in mixed if r['source']==s],key=lambda r:fingerprint(r['example_id']))
           for s in ('math','gsm')}
    chosen=[]
    while len(chosen)<SELECT and any(pools.values()):
        for source in pools:
            if pools[source] and len(chosen)<SELECT:
                chosen.append(pools[source].pop(0))
    return chosen,dict(total=len(rows),complete=len(complete),mixed=len(mixed),selected=len(chosen),
        all_correct=sum(all(s['reward'] for s in r['samples']) for r in complete),
        all_wrong=sum(not any(s['reward'] for s in r['samples']) for r in complete),
        incomplete=len(rows)-len(complete))
