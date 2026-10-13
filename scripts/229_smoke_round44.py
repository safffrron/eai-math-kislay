#!/usr/bin/env python3
"""Tiny native-Qwen residual gradients and BF16 decoder parity, no downloads."""
import copy
import contextlib
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import torch
from eaimath import frontier44 as f
from eaimath.frontier39 import script
from eaimath.frontier38 import set_module
from eaimath.week5_restore import decode_entry


def smoke():
    torch.set_num_threads(2);torch.manual_seed(4401)
    teacher=script('160_smoke_round37_qwen').tiny_qwen().bfloat16().eval()
    teacher.requires_grad_(False)
    student=copy.deepcopy(teacher);modules={}
    for name,m in list(student.named_modules()):
        if f.eligible(name,m):
            # A damaged starting representation gives a nontrivial teacher loss.
            with torch.no_grad():m.weight.mul_(.8)
            modules[name]=f.residual_linear(m,2);set_module(student,name,modules[name])
    student.train();student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    params=[p for p in student.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.01,weight_decay=0.)
    row=dict(ids=torch.randint(8,120,(64,)).tolist(),prompt_length=8)
    for step,mode in enumerate(('jsd','refresh_rkl')):
        ids,pos=f.prefix_view(row,step,context=64,positions=16);ids=torch.tensor(ids)[None]
        with torch.no_grad():target=teacher(input_ids=ids,use_cache=False,logits_to_keep=pos).logits[0]
        opt.zero_grad(set_to_none=True)
        logits=student(input_ids=ids,use_cache=False,logits_to_keep=pos).logits[0]
        loss=f.divergence(logits,target,mode);loss.backward()
        assert torch.isfinite(loss) and any(m.left.grad is not None and m.left.grad.abs().sum()>0 for m in modules.values())
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step()
    changed=0
    for m in modules.values():
        entry=dict(kind='centroid_residual',base=dict(kind='raw',data=m.base.cpu()),**m.factors())
        decoded=decode_entry(entry)
        assert torch.equal(m.effective().detach().cpu(),decoded)
        changed+=int((decoded!=m.base.cpu()).sum())
    assert changed>0
    # Exercise the actual persistence, shared first-pass continuation and pack
    # paths on tiny native weights before a multi-day job reaches those paths.
    trainer=script('225_train_round44')
    with tempfile.TemporaryDirectory(prefix='r44-native-') as tmp, contextlib.ExitStack() as stack:
        root=Path(tmp)
        for key,value in dict(ROOT=root/'weights',DATA=root/'data',EVIDENCE=root/'evidence',
                              SOURCE=root/'teacher',STEPS=4,CONTEXT=64,POSITIONS=16,
                              PARENTS={'a':root/'parent/model.safetensors'}).items():
            stack.enter_context(patch.object(f,key,value))
        f.PARENTS['a'].parent.mkdir(parents=True);f.PARENTS['a'].write_bytes(b'test identity')
        f.atomic_json(f.DATA/'manifest.json',{'test':True})
        rows=[dict(row,example_id=str(i)) for i in range(f.STEPS)]
        for name in ('offline','rollout_a','rollout_a_static_jsd_p1'):
            f.write_rows(f.DATA/(name+'.jsonl'),rows)
        f.write_rows(f.DATA/'validation.jsonl',rows[:1])
        parent=copy.deepcopy(teacher)
        with torch.no_grad():
            for n,m in parent.named_modules():
                if f.eligible(n,m):m.weight.mul_(.8)
        payload={'entries':{n+'.weight':dict(kind='raw',data=m.weight.detach().cpu())
                            for n,m in parent.named_modules() if f.eligible(n,m)}}
        trainer.load_model=lambda path,**kw:copy.deepcopy(teacher if path==str(f.SOURCE) else parent)
        trainer.train('a_static_jsd',1,'cpu')
        trainer.train('a_refresh_jsd',2,'cpu')
        trainer.read_container=lambda path:(copy.deepcopy(payload),{}, {})
        trainer.package('a_refresh_jsd',2)
        receipt=json.loads((f.EVIDENCE/'package_a_refresh_jsd_p2.json').read_text())
        assert receipt['exact_roundtrip'] and receipt['status']=='SIZE_PASS'
        trainer.load_model=lambda *args,**kw:(_ for _ in ()).throw(AssertionError('completed training reran'))
        trainer.train('a_static_jsd',1,'cpu');trainer.train('a_refresh_jsd',2,'cpu')
        trainer.package('a_refresh_jsd',2)
    print('R44 native smoke PASS: full-vocab JSD/reverse-KL backward through Qwen GDN/attention/MLP, nonzero residual gradients, changed BF16 weights, CPU decoder equality. Not full4B CUDA capacity certification.')


if __name__=='__main__':
    with script('145_smoke_round35').cpu_qwen35_kernels():smoke()
