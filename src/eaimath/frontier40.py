"""R40: learned assignments, hidden-state KD, and independent hard-example pools."""
from pathlib import Path
import hashlib
import random
from eaimath.frontier39 import (script, selected_positions, install_payload, unpack,
    supervision, atomic_json, atomic_torch, read_rows, write_rows, sha,
    SOURCE, XGDN, R34, A_CEILING, B_CEILING)

ROOT = Path('checkpoints/r40')
DATA = Path('data/r40')
EVIDENCE = Path('experiments/rounds/r40_assignment_data_frontier/runtime')
OLD = Path('experiments/rounds/r39_horizon_residual/runtime')
A_PARENT = Path('checkpoints/r39/artifacts/a_long_kd.pt')
A_ARMS = ('repeat_kd', 'diverse_kd', 'hidden_kd', 'block_qat', 'diverse_answer')
B_ARMS = ('full_uniform', 'full_balanced', 'repair_balanced')


def heldout(example_id):
    return int(hashlib.sha256(('r40:'+example_id).encode()).hexdigest(),16)%8 == 0


def choose_independent(values, keep):
    """No full/repair intersection; separate and count every rejection reason."""
    from collections import Counter
    pools={'full':[], 'repair':[]}; counts=Counter()
    for a in values:
        if not (a['correct'] and a['finished']):
            counts['unverified_or_unfinished']+=1; continue
        prefix, cont=a['prefix_ids'],a['continuation_ids']
        if len(prefix)+len(cont)>16384:
            counts['over_16384']+=1; continue
        r=supervision(prefix,cont,keep)
        if r is None:
            counts['empty_or_under128_labels']+=1; continue
        r['cut']=a['cut']
        pools['repair' if a['cut'] else 'full'].append(r)
    selected={k:min(v,key=lambda r:len(r['ids'])) for k,v in pools.items() if v}
    return selected,dict(counts)


def training_order(rows, balanced, seed=4007):
    """Same step budget for uniform/balanced on same population; <=4 hard passes
    in the balanced arm. Repeated draws never masquerade as unique problems."""
    hard=[i for i,r in enumerate(rows) if r['region']=='hard']
    anchors=[i for i,r in enumerate(rows) if r['region']=='anchor']
    if not hard or not anchors:
        raise ValueError('Need nonempty hard and anchor populations')
    steps=min(2048,8*len(hard))
    rng=random.Random(seed)
    if not balanced:
        order=[]
        while len(order)<steps:
            chunk=list(range(len(rows)));rng.shuffle(chunk);order+=chunk
        return order[:steps]
    rng.shuffle(hard);rng.shuffle(anchors)
    return [hard[(s//2)%len(hard)] if s%2==0 else anchors[(s//2)%len(anchors)] for s in range(steps)]


def begin_block(module):
    """Open a latent full-weight path at identical BF16 forward values."""
    import torch
    from types import SimpleNamespace
    from eaimath.frontier38 import make_qlinear, _ste_ops
    # Construct directly from decoded current codes: no random/cold initialization.
    weight=module.centers.detach().bfloat16().gather(1,module.codes.long()).reshape(module.out_features,module.in_features)
    dummy=SimpleNamespace(weight=weight,bias=module.bias,in_features=module.in_features,out_features=module.out_features)
    q=make_qlinear(dummy,module.entry_template['levels'],module.entry_template['group'],master=weight,centers=module.centers)
    q.centers=module.centers  # preserve the global centroid optimizer's identity
    return q


def end_block(module, original):
    import torch
    from types import SimpleNamespace
    from eaimath.frontier38 import make_centroid_linear, nearest
    codes=nearest(module.master.detach().reshape(-1,module.group),module.centers.detach().bfloat16().float())
    fraction=float((codes!=original.codes.long()).float().mean())
    entry=module.entry()
    dummy=SimpleNamespace(weight=module.master,bias=module.bias,in_features=original.in_features,out_features=original.out_features)
    frozen=make_centroid_linear(dummy,entry)
    frozen.centers=module.centers
    return frozen,fraction
