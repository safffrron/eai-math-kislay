#!/usr/bin/env python3
"""Native tiny-Qwen test of both A losses, persistent masters, and exact export."""
import copy
import torch
from eaimath.frontier42 import *
from eaimath.frontier38 import eligible,make_qlinear,make_centroid_linear,set_module,levels_for
from eaimath.week5_restore import decode_entry


def smoke():
    torch.set_num_threads(2);torch.manual_seed(42)
    teacher=script('160_smoke_round37_qwen').tiny_qwen().bfloat16();teacher.requires_grad_(False);teacher.eval()
    student=copy.deepcopy(teacher);originals={}
    for n,m in list(student.named_modules()):
        if eligible(n,m):
            originals[n]=make_centroid_linear(m,make_qlinear(m,levels_for(n,(3,3,8)),group=16).entry())
            set_module(student,n,originals[n])
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});student.train()
    row=dict(ids=torch.randint(8,120,(80,)).tolist(),prompt_length=16,
        good_ids=list(range(8,40)),bad_ids=list(range(8,32))+list(range(40,48)))
    trainer=script('202_train_round42')
    for contrast in (False,True):
        student.zero_grad(set_to_none=True)
        with torch.autograd.graph.save_on_cpu():loss,stats=trainer.loss_for(student,teacher,row,'cpu',contrast)
        loss.backward()
        assert torch.isfinite(loss) and any(m.centers.grad is not None and m.centers.grad.abs().sum()>0 for m in originals.values())
    name=next(iter(originals));original=originals[name];active=make_persistent_linear(original);set_module(student,name,active)
    with torch.autograd.graph.save_on_cpu():loss,_=trainer.loss_for(student,teacher,row,'cpu',True)
    loss.backward();assert active.master.grad is not None and active.master.grad.abs().sum()>0
    # Force a crossing to prove this is not a codebook-only path and verify the
    # native export consumes the new integer assignments, not stale templates.
    with torch.no_grad():active.master.fill_(1.)
    expected=active(torch.eye(original.in_features,dtype=torch.bfloat16))
    offset,changes=active.commit();assert changes['changed']>0
    actual=torch.nn.functional.linear(torch.eye(original.in_features,dtype=torch.bfloat16),decode_entry(original.entry()),original.bias)
    assert torch.equal(expected,actual)
    resumed=make_persistent_linear(original,offset)
    assert torch.equal(resumed(torch.eye(original.in_features,dtype=torch.bfloat16)),actual)
    print('R42 native smoke PASS: constraint/baseline backward, master gradient, changed codes, exact BF16 export and persistent revisit. Not a full4B CUDA capacity claim.')


if __name__=='__main__':
    with script('145_smoke_round35').cpu_qwen35_kernels():smoke()
