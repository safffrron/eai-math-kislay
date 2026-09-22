#!/usr/bin/env python3
"""Tiny native Qwen gradient, accepted-code BF16 round trip and rollback."""
import copy
import tempfile
import torch
from eaimath.frontier43 import *
from eaimath.frontier38 import eligible,make_qlinear,levels_for
from eaimath.week5_restore import decode_entry


def smoke():
    torch.set_num_threads(2);torch.manual_seed(4307)
    teacher=script('160_smoke_round37_qwen').tiny_qwen().bfloat16();teacher.requires_grad_(False);teacher.eval()
    student=copy.deepcopy(teacher);entries={}
    for n,m in list(student.named_modules()):
        if eligible(n,m):
            entry=make_qlinear(m,levels_for(n,(3,3,8)),group=16).entry()
            entries[n+'.weight']=entry;copy_entry(student,n+'.weight',entry)
    row=dict(ids=torch.randint(8,120,(80,)).tolist(),prompt_length=16)
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    for fragment in ('.mlp.','.linear_attn.'):
        name=next(n for n in entries if fragment in n);param=student.get_parameter(name)
        param.requires_grad_(True);student.train();param.grad=None
        with torch.autograd.graph.save_on_cpu():loss=loss_for(student,teacher,row,'cpu')
        loss.backward();assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().sum()>0
        grad=param.grad.float();param.grad=None;param.requires_grad_(False);student.eval()
        prop=code_proposal(entries[name],grad,fraction=.1)
        assert len(prop['indices'])>0
        candidate,changed=apply_proposal(entries[name],prop,1.)
        assert changed and torch.equal(candidate['centers'],entries[name]['centers'])
        original=param.detach().clone();copy_entry(student,name,candidate)
        assert torch.equal(param.cpu(),decode_entry(candidate)) and not torch.equal(original,param)
        after=values(student,teacher,[row], 'cpu');assert all(math.isfinite(x) for x in after)
        copy_entry(student,name,entries[name]);assert torch.equal(original,param)
        candidate,_=center_proposal(entries[name],grad,1.);assert torch.isfinite(decode_entry(candidate)).all()
    assert accept([1.,2.],[.9,1.9]) and not accept([1.,2.],[.8,2.1]) and not accept([1.],[float('nan')])
    # Run the actual trainer's persistence/export branch, not only the helper
    # functions. Tiny vocabulary/context keeps this CPU-only and bounded.
    trainer=script('211_train_round43_a')
    with tempfile.TemporaryDirectory(prefix='r43-native-') as tmp:
        root=Path(tmp);trainer.ROOT=root/'weights';trainer.DATA=root/'data';trainer.EVIDENCE=root/'evidence'
        trainer.RETAINED={'a_parent':root/'identity'};(root/'identity').write_bytes(b'tiny-native-smoke')
        atomic_json(trainer.DATA/'manifest.json',{'test':True})
        for name,count in [('train.jsonl',8),('accept.jsonl',4),('validation.jsonl',2)]:
            write_rows(trainer.DATA/name,[{**row,'example_id':f'{name}:{i}'} for i in range(count)])
        payload={'entries':entries}
        trainer.read_container=lambda path:(copy.deepcopy(payload),{}, {})
        trainer.models=lambda path,device:(copy.deepcopy(student),copy.deepcopy(teacher))
        trainer.train('a_codes_all',1,'cpu')
        exported=torch.load(trainer.ROOT/'artifacts/a_codes_all_s1.pt',weights_only=False)
        assert set(exported['entries'])==set(entries)
        receipt=json.loads((trainer.EVIDENCE/'train_a_codes_all_s1.json').read_text())
        assert receipt['step']==1 and len(receipt['history'])==1
        # Resume the committed endpoint; a second call must not run a model.
        trainer.models=lambda *args:(_ for _ in ()).throw(AssertionError('completed endpoint reran'))
        trainer.train('a_codes_all',1,'cpu')
    print('R43 native smoke PASS: MLP/GDN checkpointed native weight gradients; sparse code changes; fixed centers; exact BF16 decode; rollback; center control. Not a full4B CUDA capacity test.')


if __name__=='__main__':
    with script('145_smoke_round35').cpu_qwen35_kernels():smoke()
