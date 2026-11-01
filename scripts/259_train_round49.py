#!/usr/bin/env python3
"""Frozen-code diagonal recovery: actual BF16 materialization inside checkpointed forwards."""
import argparse
import gc
import math
import random
import shutil
import time
import torch
import torch.nn.functional as F
from eaimath import frontier49 as f
from eaimath.frontier38 import set_module
from eaimath.model import load_model
from eaimath.week5_container import read_container


def sites(row, seed):
    start, stop = row['prompt_length']-1, len(row['ids'])-1
    if not 0 <= start < stop < f.CONTEXT:
        raise ValueError('Invalid complete-solution training boundary')
    return torch.tensor(sorted(random.Random(seed).sample(range(start, stop), min(f.POSITIONS, stop-start))))


def distillation(student, teacher, targets):
    ce = F.cross_entropy(student.float(), targets)
    if teacher is None:
        return ce, ce.detach()*0
    logp = F.log_softmax(student.float(), dim=-1)
    logq = F.log_softmax(teacher.float(), dim=-1)
    kl = F.kl_div(logp, logq, log_target=True, reduction='batchmean')
    return ce, kl


def install(model):
    model.requires_grad_(False)
    modules = {}
    for name, layer in list(model.named_modules()):
        if isinstance(layer, torch.nn.Linear) and f.old.tensor_role(name+'.weight') in ('mlp', 'gdn', 'attention'):
            wrapped = f.gain_linear(layer)
            set_module(model, name, wrapped); modules[name] = wrapped
    if len(modules) != 200:
        raise ValueError(f'Gain scope {len(modules)}/200')
    return modules


def train(name, device='cuda:0'):
    spec = f.ARMS[name]
    parent = spec['parent']
    if parent in f.ARMS:
        result = f.script('258_build_round49').build(parent)
        if result['status'] != 'SIZE_PASS':
            f.atomic_json(f.EVIDENCE/('decision_'+name+'.json'), dict(status='BLOCKED_PARENT_SIZE', parent=parent))
            return
    with f.locked(name):
        if f.build_receipt(name):
            print('[R49 train] reused '+name, flush=True); return
        work = f.ROOT/'learning'/name
        work.mkdir(parents=True, exist_ok=True)
        contract = dict(version=f.VERSION, recipe=spec, parent_sha256=f.sha(f.package(parent)/'model.safetensors'),
            train_sha=f.sha(f.DATA/'train.jsonl'), validation_sha=f.sha(f.DATA/'validation.jsonl'),
            source_sha=f.sha(f.DATA/'source-manifest.json'), seed=f.TRAIN_SEED, steps=f.STEPS, accum=f.ACCUM,
            positions=f.POSITIONS, context=f.CONTEXT, lr=2e-4, lr_end=2e-5, trust=1e-3,
            gain_log_bound=.2, selection='minimum validation KL+0.1CE; identity baseline included')
        state_path = work/'resume.pt'
        saved = torch.load(state_path, map_location='cpu', weights_only=False) if state_path.exists() else None
        if saved and saved['contract'] != contract:
            raise ValueError('Training resume contract changed')
        torch.set_num_threads(8); torch.manual_seed(f.TRAIN_SEED)
        torch.backends.cuda.matmul.allow_tf32 = False
        model_path, _ = f.evaluation_module().ready('train_'+name, f.package(parent))
        student = load_model(str(model_path), device=device, multimodal=True)
        teacher = load_model(str(f.SOURCE), device=device, multimodal=True).eval().requires_grad_(False)
        for model in (student, teacher):
            for n, m in model.named_modules():
                if n.split('.')[-1] in ('visual', 'vision_tower'):
                    m.to('cpu'); break
        modules = install(student)
        params = {n: p for n, p in student.named_parameters() if p.requires_grad}
        optimizer = torch.optim.AdamW(params.values(), lr=contract['lr'], weight_decay=0., foreach=False)
        student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        rows = f.read_rows(f.DATA/'train.jsonl')
        validation = f.read_rows(f.DATA/'validation.jsonl')
        # Fixed32 validation questions, balanced by source; never generation-test labels.
        val_select = sum(([r for r in validation if r['source'] == source][:16] for source in ('math', 'gsm')), [])
        if len(rows) != 1024 or len(validation) != 128 or len(val_select) != 32:
            raise ValueError('Frozen training/validation population incomplete')
        order = list(range(len(rows))); random.Random(f.TRAIN_SEED).shuffle(order)
        history, validations, start = [], [], 0
        def parameters():
            return {n: p.detach().cpu().clone() for n, p in params.items()}
        def load(values):
            with torch.no_grad():
                for n, p in params.items():
                    p.copy_(values[n])
        def logits(model, row, pos):
            ids = torch.tensor(row['ids'], device=device)[None]
            pos = pos.to(device)
            return model(input_ids=ids, use_cache=False, logits_to_keep=pos).logits[0], ids[0, pos+1]
        def validate():
            student.eval(); values = []
            with torch.no_grad():
                for i, row in enumerate(val_select):
                    pos = sites(row, 49000+i)
                    target, _ = logits(teacher, row, pos)
                    actual, labels = logits(student, row, pos)
                    ce, kl = distillation(actual, target, labels)
                    values.append((float(ce), float(kl)))
            result = dict(ce=sum(x[0] for x in values)/len(values), kl=sum(x[1] for x in values)/len(values))
            result['score'] = result['kl']+.1*result['ce']
            if not math.isfinite(result['score']):
                raise RuntimeError('Nonfinite held-out recovery loss')
            student.train()
            return result
        if saved:
            load(saved['parameters']); optimizer.load_state_dict(saved['optimizer'])
            start, history, validations = saved['step'], saved['history'], saved['validations']
            best = saved['best']
            torch.set_rng_state(saved['rng'])
            if str(device).startswith('cuda'):
                torch.cuda.set_rng_state(saved['cuda_rng'], device)
            del saved
        else:
            baseline = validate(); validations.append(dict(step=0, **baseline))
            best = dict(step=0, score=baseline['score'], parameters=parameters())
        def snapshot(step):
            return dict(contract=contract, step=step, history=history, validations=validations, best=best,
                parameters=parameters(), optimizer=optimizer.state_dict(), rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(device) if str(device).startswith('cuda') else None)
        f.atomic_torch(state_path, snapshot(start))
        began = time.monotonic(); student.train()
        for step in range(start, f.STEPS):
            optimizer.zero_grad(set_to_none=True)
            lr = contract['lr_end']+.5*(contract['lr']-contract['lr_end'])*(1+math.cos(math.pi*step/f.STEPS))
            for group in optimizer.param_groups:
                group['lr'] = lr
            stats = []
            for micro in range(f.ACCUM):
                row = rows[order[(step*f.ACCUM+micro) % len(order)]]
                pos = sites(row, f.TRAIN_SEED+step*f.ACCUM+micro)
                target = None
                if spec['objective'] == 'kd':
                    with torch.no_grad():
                        target, _ = logits(teacher, row, pos)
                actual, labels = logits(student, row, pos)
                ce, kl = distillation(actual, target, labels)
                trust = torch.stack([p.square().mean() for p in params.values()]).mean()
                loss = (kl+.1*ce if spec['objective'] == 'kd' else ce)+contract['trust']*trust
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite recovery loss; no skipped update')
                (loss/f.ACCUM).backward()
                stats.append((float(ce.detach()), float(kl.detach())))
                del loss, ce, kl, actual, target, trust
            norm = torch.nn.utils.clip_grad_norm_(params.values(), 1., error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                for p in params.values():
                    p.clamp_(-.2, .2)
            history.append(dict(step=step+1, ce=sum(x[0] for x in stats)/f.ACCUM,
                kl=sum(x[1] for x in stats)/f.ACCUM, grad_norm=float(norm), lr=lr))
            if (step+1) % 64 == 0 or step+1 == f.STEPS:
                value = validate(); validations.append(dict(step=step+1, **value))
                if value['score'] < best['score']:
                    best = dict(step=step+1, score=value['score'], parameters=parameters())
                print(f'[R49 {name}] validation step{step+1}: {value}; selected step{best["step"]}', flush=True)
            if (step+1) % 16 == 0 or step+1 == f.STEPS:
                f.atomic_torch(state_path, snapshot(step+1))
                print(f'[R49 {name}] {step+1}/{f.STEPS} updates; CE{history[-1]["ce"]:.4f}; '
                      f'KL{history[-1]["kl"]:.4f}; {(time.monotonic()-began)/3600:.2f}h', flush=True)
        load(best['parameters'])
        gains = {}; changed = 0
        with torch.no_grad():
            for n, layer in modules.items():
                changed += int((f.effective_weight(layer.base, layer.log_in, layer.log_out) != layer.base).sum())
                gains[n+'.weight'] = dict(log_in=layer.log_in.detach().cpu().clone(),
                                         log_out=layer.log_out.detach().cpu().clone())
        max_memory = torch.cuda.max_memory_allocated(device) if str(device).startswith('cuda') else None
        f.atomic_torch(work/'gains.pt', gains)
        report = dict(contract=contract, history=history, validation=validations, selected_step=best['step'],
            changed_weight_elements=changed, trainable_parameters=sum(p.numel() for p in params.values()),
            max_cuda_allocated=max_memory, status='TRAINED' if changed else 'IDENTITY_SELECTED')
        student = teacher = modules = optimizer = params = None
        gc.collect()
        if str(device).startswith('cuda'):
            torch.cuda.empty_cache()
        payload, assets, _ = read_container(f.package(parent), workers=4)
        for key, gain in gains.items():
            payload['entries'][key] = dict(kind='r49_gain', base=payload['entries'][key], **gain)
        payload['r49_recipe'] = spec
        f.publish(name, payload, assets, dict(version=f.VERSION, recipe=spec, training=report), reuse=f.package(parent))
        f.atomic_json(f.EVIDENCE/('train_'+name+'.json'), report)
        if model_path.is_dir() and not model_path.is_symlink() and (model_path/'r48-restore.json').exists():
            shutil.rmtree(model_path)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name', choices=[n for n, r in f.ARMS.items() if r['method'] == 'gain'])
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args(); train(args.name, args.device)
