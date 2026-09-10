#!/usr/bin/env python3
"""Continue R38 physical centroids, with optional merged low-rank GDN capacity."""
import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from eaimath.frontier39 import *
from eaimath.frontier38 import set_module, recursive_bytes
from eaimath.frontier35 import single_sequence_ids
from eaimath.model import load_model, load_tokenizer, save_checkpoint


def encode(tokenizer, rows):
    from eaimath.answers import answers_match, extract_answer
    result = []
    for row in rows:
        solutions = [s for s in row['solutions'] if s and answers_match(extract_answer(s), row['answer'])]
        if not solutions:
            continue
        prompt = single_sequence_ids(tokenizer.apply_chat_template(
            [{'role':'user','content':row['problem']+'\nPlease reason carefully and put the final answer in \\boxed{}.'}],
            tokenize=True, add_generation_prompt=True, enable_thinking=True))
        solution = min(solutions, key=len).strip()
        if solution.startswith('<think>'):
            solution = solution[len('<think>'):].lstrip()
        if '</think>' not in solution:
            solution += '\n</think>\n\\boxed{'+str(row['answer'])+'}'
        completion = single_sequence_ids(tokenizer.encode(solution, add_special_tokens=False))
        if not completion or completion[-1] not in (248044,248046):
            completion.append(248046)
        result.append({'example_id':row['example_id'], 'ids':prompt+completion, 'prompt_length':len(prompt)})
    return result


def loss_for(student, teacher, row, keep, length, hybrid, device):
    ids = torch.tensor(row['ids'][:length], device=device)
    pos = selected_positions(len(ids), row['prompt_length']).to(device)
    if len(pos) == 0:
        raise ValueError('training prompt leaves no completion positions')
    with torch.no_grad():
        target = teacher(input_ids=ids[None], use_cache=False, logits_to_keep=pos).logits[0][:,keep].float().softmax(-1)
    logits = student(input_ids=ids[None], use_cache=False, logits_to_keep=pos).logits[0][:,keep].float()
    kl = F.kl_div(logits.log_softmax(-1), target, reduction='batchmean')
    ce = logits.sum()*0.
    # CE only on complete verified trajectories. Cropped prefixes get KD, not
    # a fabricated termination label. The final thought/answer/EOS is included.
    complete = len(row['ids']) <= length
    if hybrid and complete:
        labels = ids[pos+1]
        mapped = torch.searchsorted(keep, labels)
        mask = (mapped < len(keep)) & (keep[mapped.clamp_max(len(keep)-1)] == labels)
        if mask.any():
            ce = F.cross_entropy(logits[mask], mapped[mask])
    loss = kl + .5*ce
    return loss, {'kl':float(kl.detach()), 'ce':float(ce.detach()), 'positions':len(pos),
                  'complete':complete, 'context_tokens':len(ids)}


def restore(artifact, out):
    model = load_model(str(SOURCE), device='cpu', multimodal=True)
    tokenizer = load_tokenizer(str(SOURCE))
    payload = torch.load(artifact, map_location='cpu', weights_only=False)
    install_payload(model, payload, tokenizer)
    save_checkpoint(model, out, source_model=str(SOURCE))
    atomic_json(out/'keep_ids.json', payload['keep_ids'].tolist())
    atomic_json(out/'restore_report.json', {'artifact_sha256':sha(artifact), 'decoded_on':'cpu', 'format':payload['format']})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('arm', choices=(*A_ARMS,'restore'))
    parser.add_argument('--artifact',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--steps',type=int,default=1024)
    parser.add_argument('--device',default='cuda:0')
    args = parser.parse_args()
    if args.arm == 'restore':
        restore(args.artifact,args.out)
        return
    torch.set_num_threads(8)
    torch.manual_seed(3903)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    length = 1536 if args.arm == 'short_kd' else 8192
    hybrid = args.arm in ('long_answer','long_residual')
    rank = 16 if args.arm == 'long_residual' else 0
    tokenizer = load_tokenizer(str(SOURCE))
    train, val = [encode(tokenizer,read_rows(DATA/f'a_{split}.jsonl')) for split in ('train','val')]
    # Same eligible problems/order in all four arms; context length is treatment.
    train = [r for r in train if r['prompt_length'] < 1400]
    val = [r for r in val if r['prompt_length'] < 1400]
    if len(train) < 256 or len(val) < 32:
        raise RuntimeError(f'Insufficient verified source problems: {len(train)}/{len(val)}')
    payload = torch.load(A_PARENT,map_location='cpu',weights_only=False)
    student = load_model(str(SOURCE), device=args.device,multimodal=True)
    install_payload(student,payload,tokenizer)
    student.requires_grad_(False)
    names = []
    for key,entry in payload['entries'].items():
        if entry['kind'] != 'learned_centroids':
            continue
        name = key.removesuffix('.weight')
        r = rank if '.linear_attn.' in name else 0
        set_module(student,name,trainable_linear(student.get_submodule(name),entry,r))
        names.append(name)
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    student.train()
    teacher = load_model(str(SOURCE),device=args.device,multimodal=True)
    teacher.requires_grad_(False)
    teacher.eval()
    keep = payload['keep_ids'].long().sort().values.to(args.device)
    named = {n:p for n,p in student.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(named.values(),lr=1e-5,weight_decay=0.,foreach=False)
    work = ROOT/'learning'/args.arm
    work.mkdir(parents=True,exist_ok=True)
    resume = work/'resume.pt'
    contract = {'parent':sha(A_PARENT),'data':sha(DATA/'manifest.json'),'arm':args.arm,
                'steps':args.steps,'length':length,'rank':rank,'lr':1e-5,'version':1}
    start, history, best, best_step = 0, [], float('inf'), 0
    def snapshot():
        return {n:p.detach().cpu().clone() for n,p in named.items()}
    def apply(values):
        with torch.no_grad():
            for n,p in named.items():
                p.copy_(values[n])
    if resume.exists():
        saved = torch.load(resume,map_location=args.device,weights_only=False)
        assert saved['contract'] == contract, 'A continuation contract changed'
        apply(saved['parameters'])
        optimizer.load_state_dict(saved['optimizer'])
        start, history, best, best_step = saved['step'],saved['history'],saved['best'],saved['best_step']
        del saved
    order = list(range(len(train)))
    random.Random(3904).shuffle(order)
    started = time.time()
    def validate(step):
        nonlocal best,best_step
        student.eval()
        with torch.no_grad():
            rows = [loss_for(student,teacher,r,keep,8192,True,args.device)[1] for r in val]
        metric = sum(r['kl']+.5*r['ce'] for r in rows)/len(rows)
        report = {'step':step,'validation_common_8192_kl_ce':metric,
                  'validation_kl':sum(r['kl'] for r in rows)/len(rows),
                  'validation_ce':sum(r['ce'] for r in rows)/len(rows)}
        history.append(report)
        if metric < best:
            best,best_step = metric,step
            atomic_torch(work/'best.pt',snapshot())
        student.train()
        print(f'[R39 A {args.arm}] validation {json.dumps(report)}; best step={best_step}',flush=True)
    if start == 0:
        validate(0)
    recent = []
    for step in range(start,args.steps):
        optimizer.zero_grad(set_to_none=True)
        loss,stats = loss_for(student,teacher,train[order[step%len(order)]],keep,length,hybrid,args.device)
        if not torch.isfinite(loss):
            raise RuntimeError('nonfinite A loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(named.values(),1.)
        optimizer.step()
        recent.append(stats)
        if (step+1)%256 == 0 or step+1 == args.steps:
            validate(step+1)
        if (step+1)%64 == 0 or step+1 == args.steps:
            history.append({'step':step+1,'train_window':{k:sum(r[k] for r in recent)/len(recent) for k in ('kl','ce','positions','context_tokens','complete')}})
            recent = []
            atomic_torch(resume,{'contract':contract,'parameters':snapshot(),'optimizer':optimizer.state_dict(),
                                'step':step+1,'history':history,'best':best,'best_step':best_step})
            atomic_json(EVIDENCE/f'a_{args.arm}_training.json',{'status':'training','history':history,'step':step+1})
            print(f'[R39 A {args.arm}] {step+1}/{args.steps}; elapsed {(time.time()-started)/3600:.2f}h',flush=True)
    apply(torch.load(work/'best.pt',map_location='cpu',weights_only=False))
    payload['format'] = FORMAT
    for name in names:
        payload['entries'][name+'.weight'] = student.get_submodule(name).entry()
    payload['training'] = {**contract,'best_step':best_step,'selection':'common held-out 8192 KL + 0.5 complete-trace CE; no generation selection',
        'unique_train':len(train),'unique_val':len(val),'complete_8192_train':sum(len(r['ids'])<=8192 for r in train),
        'complete_8192_val':sum(len(r['ids'])<=8192 for r in val),'history':history}
    artifact = ROOT/'artifacts'/f'a_{args.arm}.pt'
    atomic_torch(artifact,payload)
    report = {**payload['training'],'status':'complete','disk_bytes':artifact.stat().st_size,
              'tensor_bytes':recursive_bytes(payload),'margin_bytes':A_CEILING-artifact.stat().st_size,'sha256':sha(artifact)}
    atomic_json(Path(str(artifact)+'.json'),report)
    atomic_json(EVIDENCE/f'a_{args.arm}_training.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='history'},indent=2))


if __name__ == '__main__':
    main()
