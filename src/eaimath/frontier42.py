"""R42 verified constraints, persistent assignments, and physically budgeted B.

Training-only symbolic labels; no solver, lookup table, or ensemble at inference.
"""
from pathlib import Path
from fractions import Fraction
import hashlib
import math
import random
from eaimath.frontier41 import script, summary, encoded, quality_flags, selected_positions
from eaimath.frontier38 import (SOURCE, R13, XGDN, atomic_json, atomic_torch,
                              read_rows, write_rows, sha)

ROOT = Path('checkpoints/r42')
DATA = Path('data/r42')
EVIDENCE = Path('experiments/rounds/r42_constraint_codes/runtime')
A_PARENT = Path('checkpoints/r40/artifacts/a_diverse_answer.pt')
RETAINED = {'a_parent': A_PARENT,
    'a_hidden': Path('checkpoints/r41/artifacts/a_hidden8.pt'),
    'b_parent': Path('checkpoints/week05-budget/b_budget_protect_down/model.safetensors'),
    'x_gdn': XGDN}
A_ARMS = ('a_fixed', 'a_move', 'a_fixed_constraint', 'a_move_constraint')
B_ARMS = ('b_whole_weight', 'b_tile_weight', 'b_tile_activation')
STEPS = 6144
BLOCK = 32
SNAPSHOTS = (3072, 6144)
B_TARGET = 1_720_000_000
TILE = 256


def frac(x):
    x = Fraction(x)
    return str(x.numerator) if x.denominator == 1 else f'{x.numerator}/{x.denominator}'


def constraint_problem(family, rng, *, heldout=False):
    """Generate exact arithmetic certificates before rendering any model text.

    Two composition families are held out entirely, not just new random seeds.
    Negative steps have the same linguistic template and a false numeric RHS.
    """
    a, b, x = rng.randint(2,19), rng.randint(2,49), rng.randint(2,39)
    if family == 'linear':
        c=a*x+b
        problem=f'A real number t satisfies {a}t + {b} = {c}. Determine t.'
        value, wrong = Fraction(c-b), Fraction(c+b)
        lead=f'Subtracting {b} gives {a}t = '
        answer=Fraction(x); ending=f'Dividing by {a} gives t = {frac(answer)}.'
    elif family == 'fraction':
        d=rng.randint(3,31); e=rng.randint(2,29)
        problem=f'Compute the exact value of ({a}/{d} + {b}/{e}) - {x}/{d}.'
        value=Fraction(a,d)+Fraction(b,e)-Fraction(x,d)
        wrong=Fraction(a,d)+Fraction(b,e)+Fraction(x,d)
        lead='Combining the signed fractions gives '
        answer=value; ending=f'The requested value is {frac(answer)}.'
    elif family == 'binomial':
        d=rng.randint(5,13); p=rng.randint(1,d-1)
        if 2*p==d:p=1
        n=rng.randint(4,11); k=rng.randint(1,n-1)
        problem=f'Each of {n} independent devices activates with probability {p}/{d}. What is the probability that exactly {k} activate? Give an exact fraction.'
        value, wrong=Fraction(d-p,d),Fraction(p,d)
        lead='The probability of a device not activating is '
        answer=math.comb(n,k)*Fraction(p,d)**k*value**(n-k)
        ending=f'Thus the binomial formula gives {math.comb(n,k)} * ({p}/{d})^{k} * ({frac(value)})^{n-k} = {frac(answer)}.'
    elif family == 'subsets':
        n=rng.randint(5,70); k=rng.randint(1,n-2)
        problem=f'A subset is chosen uniformly from all subsets of {n} labelled objects, including the empty subset. What is the probability it includes each of {k} designated objects?'
        value, wrong=Fraction(2**n),Fraction(2**n-1)
        lead='The number of equally likely outcomes in the sample space is '
        answer=Fraction(1,2**k);ending=f'There are {2**(n-k)} favourable subsets, giving probability {frac(answer)}.'
    elif family == 'modular':
        m=rng.choice((23,29,31,37,41,43,47)); a=rng.randrange(2,m);x=rng.randrange(1,m)
        r=a*x%m; inv=pow(a,-1,m)
        problem=f'Find the least nonnegative integer z satisfying {a}z congruent to {r} modulo {m}.'
        value=Fraction(inv*r%m);wrong=Fraction((-inv*r)%m)
        lead=f'Multiplication by the inverse {inv} gives z congruent modulo {m} to '
        answer=value;ending=f'This is already in the interval from 0 to {m-1}.'
    elif family == 'coordinate':
        d=rng.randint(3,20);gx=rng.randint(d+1,40);h=rng.randint(2,25)
        c2=gx*gx+h*h;d2=(gx-d)**2+h*h
        problem=f'In Cartesian coordinates C=(0,0), D=({d},0), and G=(u,v) with v positive. The squared distances CG and DG are {c2} and {d2}, respectively. Find u.'
        value=Fraction(c2-d2+d*d);wrong=Fraction(c2-d2-d*d)
        lead=f'Subtracting the squared-distance equations gives {2*d}u = '
        answer=Fraction(gx);ending=f'Dividing by {2*d} gives u = {gx}.'
    elif family == 'composition':
        c=rng.randint(2,13);y=a*x+b;z=c*y-a
        problem=f'The operations t -> {a}t+{b} and then s -> {c}s-{a} send an unknown t to {z}. Recover t.'
        value=Fraction(z+a,c);wrong=Fraction(z-a,c)
        lead='Undoing the last operation gives the intermediate value '
        answer=Fraction(x);ending=f'Undoing the first operation gives ({frac(value)}-{b})/{a} = {x}.'
    elif family == 'without_replacement':
        n=rng.randint(6,30);k=rng.randint(2,n-2)
        problem=f'A bag has {n} distinct balls, of which {k} are marked. Two balls are drawn uniformly without replacement. What is the probability both are marked?'
        value=Fraction(k-1,n-1);wrong=Fraction(k,n)
        lead='Given the first ball was marked, the probability the second is marked is '
        answer=Fraction(k,n)*value;ending=f'Multiplying by {k}/{n} gives {frac(answer)}.'
    else:raise ValueError(family)
    assert value!=wrong
    good,bad=lead+frac(value)+'.',lead+frac(wrong)+'.'
    return dict(example_id='constraint42:'+hashlib.sha256(problem.encode()).hexdigest()[:20],
        problem=problem,answer=frac(answer),good=good,bad=bad,
        solution=good+' '+ending+'\n</think>\n\\boxed{'+frac(answer)+'}',family=family,
        certificate=dict(valid=frac(value),invalid=frac(wrong),answer=frac(answer)),
        heldout_family=heldout)


def constraint_set(count, seed, *, heldout=False):
    families=('composition','without_replacement') if heldout else ('linear','fraction','binomial','subsets','modular','coordinate')
    rng=random.Random(seed);result=[];seen=set()
    while len(result)<count:
        r=constraint_problem(families[len(result)%len(families)],rng,heldout=heldout)
        if r['example_id'] in seen:continue
        result.append(r);seen.add(r['example_id'])
    return result


def encode_constraint(tokenizer,row):
    from eaimath.frontier35 import single_sequence_ids
    base=encoded(tokenizer,{**row,'solutions':[row['solution']]})
    prefix=base['ids'][:base['prompt_length']]
    return {**base,'good_ids':prefix+single_sequence_ids(tokenizer.encode(row['good'],add_special_tokens=False)),
        'bad_ids':prefix+single_sequence_ids(tokenizer.encode(row['bad'],add_special_tokens=False)),
        'family':row['family'],'certificate':row['certificate']}


def make_persistent_linear(original, state=None):
    """Only the active layer owns GPU latent weights; same centroid gradient as control.

    CPU state stores distances from the last committed BF16 center. It survives
    layer revisits; optimizer moments are managed by the training checkpoint.
    """
    import torch
    import torch.nn.functional as F
    from eaimath.frontier38 import _ste_ops, nearest
    Round, Select=_ste_ops()
    class PersistentLinear(torch.nn.Module):
        def __init__(self):
            super().__init__();self.centers=original.centers
            self.register_buffer('bias',original.bias)
            self.group=original.entry_template['group']
            self.shape=(original.out_features,original.in_features)
            base=self.centers.detach().bfloat16().float().gather(1,original.codes.long())
            if state is not None:base=base+state.to(base.device)
            self.master=torch.nn.Parameter(base.reshape(self.shape).clone())
        def forward(self,x):
            c=Round.apply(self.centers,1.)
            master=self.master.reshape(-1,self.group)
            with torch.no_grad():codes=nearest(master,c)
            w=Select.apply(master,c.gather(1,codes)).reshape(self.shape).to(x.dtype)
            return F.linear(x,w,self.bias)
        def commit(self):
            from eaimath.pack import pack_bits
            from eaimath.a_promotion import _pack_trits
            with torch.no_grad():
                c=self.centers.detach().bfloat16();codes=nearest(self.master.reshape(-1,self.group),c.float())
                before=c.float().gather(1,original.codes.long());after=c.float().gather(1,codes)
                changes=int((codes!=original.codes.long()).sum());count=codes.numel()
                decoded_changed=int((before!=after).sum());absolute_change=float((before-after).abs().sum())
                offset=(self.master.reshape(-1,self.group)-c.float().gather(1,codes)).detach().cpu()
                original.codes.copy_(codes.to(original.codes.dtype))
                raw=codes.byte().cpu().numpy().reshape(-1);levels=original.entry_template['levels']
                packed=_pack_trits(raw) if levels==3 else torch.from_numpy(pack_bits(raw,int(math.log2(levels))).copy())
                original.entry_template={**original.entry_template,'codes':packed}
            return offset,dict(changed=changes,count=count,decoded_changed=decoded_changed,absolute_change=absolute_change)
    return PersistentLinear()


def gptq_arrays(entry):
    from eaimath.pack import unpack_bits
    ins,outs=entry['code_shape']
    codes=unpack_bits(entry['packed'].numpy(),entry['bits'],ins*outs).reshape(ins,outs)
    zeros=None
    if entry.get('zero_value') is None:
        zs=entry['zero_shape'];zeros=unpack_bits(entry['zero_packed'].numpy(),entry['bits'],math.prod(zs)).reshape(zs)
    return codes,zeros


def crop_gptq(entry,start,stop,arrays=None):
    """Slice output rows, preserving calibrated scales/zero-points and g_idx."""
    import torch
    from eaimath.pack import unpack_bits,pack_bits
    if entry['kind']!='gptq_codes':raise ValueError('Only calibrated GPTQ entries can be tiled')
    ins,outs=entry['code_shape']
    if not 0<=start<stop<=outs:raise ValueError('Invalid row interval')
    all_codes,all_zeros=gptq_arrays(entry) if arrays is None else arrays
    codes=all_codes[:,start:stop]
    result={**entry,'packed':torch.from_numpy(pack_bits(codes.reshape(-1),entry['bits']).copy()),
            'code_shape':(ins,stop-start),'scale':entry['scale'][:,start:stop].clone()}
    if 'shape' in entry:result['shape']=(stop-start,ins)
    if entry.get('zero_value') is None:
        z=all_zeros[:,start:stop]
        result.update(zero_packed=torch.from_numpy(pack_bits(z.reshape(-1),entry['bits']).copy()),zero_shape=tuple(z.shape))
    return result


def mixed_rows(high,low,selected,tile=TILE):
    """Merge adjacent row choices to limit selectors/metadata; store no unused copy."""
    outs=high['code_shape'][1];flags=[i in selected for i in range(math.ceil(outs/tile))]
    if not any(flags):return high
    if all(flags):return low
    segments=[];start=0;arrays={False:gptq_arrays(high),True:gptq_arrays(low)}
    for i in range(1,len(flags)+1):
        if i==len(flags) or flags[i]!=flags[start]:
            segments.append(crop_gptq(low if flags[start] else high,start*tile,min(i*tile,outs),arrays[flags[start]]));start=i
    return dict(kind='row_mixture',shape=(outs,high['code_shape'][0]),parts=segments)


def budget_select(options,required,arm):
    key='activation' if arm=='b_tile_activation' else 'weight'
    candidates=[r for r in options if r['saving']>0 and math.isfinite(r[key])]
    candidates.sort(key=lambda r:(r['down'],r[key]/r['saving'],r['name'],r['tile']))
    chosen=[];saved=0
    for r in candidates:
        if saved>=required:break
        chosen.append(r);saved+=r['saving']
    if saved<required:raise ValueError('MLP-only savings inadequate; no silent GDN downgrade')
    return chosen
