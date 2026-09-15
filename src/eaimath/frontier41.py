"""R41: physical eligibility, solution learning and independent transfer."""
from pathlib import Path
import json
import random
import re
from eaimath.frontier39 import script, selected_positions, install_payload
from eaimath.frontier38 import atomic_json, atomic_torch, read_rows, write_rows, sha, SOURCE, XGDN, R34

ROOT = Path('checkpoints/r41')
DATA = Path('data/r41')
EVIDENCE = Path('experiments/rounds/r41_solution_transfer/runtime')
A_PARENT = Path('checkpoints/r40/artifacts/a_diverse_answer.pt')
B_PARENT = Path('checkpoints/week05-budget/b_budget_protect_down/model.safetensors')
B_RANK = 2
A_ARMS = ('a_ce8', 'a_hidden8', 'a_relation8', 'a_ce16')
B_ARMS = ('b_uniform', 'b_balanced')
SPECS = {a: dict(context=16384 if a.endswith('16') or a.startswith('b_') else 8192,
                 steps=2048 if a.startswith('a_') else 1024,
                 hidden=.1 if a=='a_hidden8' else 0., relation=.1 if a=='a_relation8' else 0.)
         for a in A_ARMS+B_ARMS}
RETAINED = {'r40_ce': A_PARENT,
    'r40_hidden': Path('checkpoints/r40/artifacts/a_hidden_kd.pt'),
    'r40_diverse': Path('checkpoints/r40/artifacts/a_diverse_kd.pt'),
    'r39_parent': Path('checkpoints/r39/artifacts/a_long_kd.pt'),
    'x_gdn': XGDN, 'r34': R34, 'week5_b': B_PARENT}


def quality_flags(problem, answer):
    """Deterministic source hygiene, NOT proof checking or clean-data certification."""
    flags=[]
    if not str(problem).strip() or not str(answer).strip(): flags.append('empty')
    if '\\boxed' in problem or '\\fbox' in problem: flags.append('answer_marker_in_question')
    if re.search(r'\b(figure|diagram|image|shown below|following graph)\b', problem, re.I): flags.append('missing_visual_risk')
    if any(ord(c)<32 and c not in '\n\r\t' for c in problem): flags.append('control_character')
    if len(problem)<60: flags.append('short_statement_review_risk')
    return flags


def encoded(tokenizer, row):
    from eaimath.frontier35 import single_sequence_ids
    instruction=script('188_eval_week5_budget').INSTRUCTION
    prompt=single_sequence_ids(tokenizer.apply_chat_template(
        [{'role':'user','content':instruction+'\n\nProblem:\n'+row['problem'].strip()}],
        tokenize=True,add_generation_prompt=True,enable_thinking=True))
    solution=min(row['solutions'],key=len).strip()
    if solution.startswith('<think>'): solution=solution[len('<think>'):].lstrip()
    if '</think>' not in solution: solution+='\n</think>\n\\boxed{'+row['answer']+'}'
    completion=single_sequence_ids(tokenizer.encode(solution,add_special_tokens=False))
    if not completion or completion[-1] not in (248044,248046): completion.append(248046)
    return dict(example_id=row['example_id'],problem=row['problem'],answer=row['answer'],
                ids=prompt+completion,prompt_length=len(prompt))


def training_order(rows, steps, balanced=False):
    rng=random.Random(4107)
    if balanced:
        hard=[i for i,r in enumerate(rows) if r['region']=='hard']
        anchor=[i for i,r in enumerate(rows) if r['region']=='anchor']
        if not hard or not anchor: raise ValueError('Balanced training requires both strata')
        rng.shuffle(hard);rng.shuffle(anchor)
        return [hard[(s//2)%len(hard)] if s%2==0 else anchor[(s//2)%len(anchor)] for s in range(steps)]
    result=[]
    while len(result)<steps:
        indices=list(range(len(rows)));rng.shuffle(indices);result.extend(indices)
    return result[:steps]


def relational_loss(student, teacher):
    """Token-token cosine geometry; project-native RKD-inspired loss, not proof fidelity."""
    import torch.nn.functional as F
    s=F.normalize(student.float(),dim=-1);t=F.normalize(teacher.detach().float(),dim=-1)
    if len(s)<2:return s.sum()*0
    # Off-diagonal pairs only; avoid trivial matching unit diagonals.
    d=(s@s.T-t@t.T).square()
    return (d.sum()-d.diagonal().sum())/(len(s)*(len(s)-1))


def summary(rows):
    from collections import Counter
    n=len(rows)
    if not n: raise ValueError('Empty evaluation')
    taxonomy=Counter('budget_exhausted' if not r['finished'] else 'unparsed' if r.get('predicted') is None else 'finished_wrong'
                     for r in rows if not r['correct'])
    return dict(n=n,correct=sum(r['correct'] for r in rows),accuracy=sum(r['correct'] for r in rows)/n,
        trunc=sum(not r['finished'] for r in rows)/n,mean_tokens=sum(r['num_generated_tokens'] for r in rows)/n,
        wrong_taxonomy=dict(taxonomy),correct_truncated=sum(r['correct'] and not r['finished'] for r in rows))
