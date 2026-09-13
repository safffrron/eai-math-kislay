#!/usr/bin/env python3
"""Tiny native-Qwen hidden KD and rotating master/export check; no downloads."""
import copy
import torch
from eaimath.frontier40 import script,begin_block,end_block
from eaimath.frontier38 import make_qlinear,make_centroid_linear,eligible,set_module,levels_for,unpack_entry


def smoke():
    torch.set_num_threads(2);torch.manual_seed(40)
    teacher=script('160_smoke_round37_qwen').tiny_qwen().bfloat16();teacher.requires_grad_(False);teacher.eval()
    student=copy.deepcopy(teacher)
    names=[n for n,m in student.named_modules() if eligible(n,m)]
    for name in names:
        linear=student.get_submodule(name);entry=make_qlinear(linear,levels_for(name,(3,3,8)),group=16).entry()
        set_module(student,name,make_centroid_linear(linear,entry))
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});student.train()
    original=student.get_submodule(names[0]);opened=begin_block(original);set_module(student,names[0],opened)
    assert opened.centers is original.centers
    row={'ids':torch.randint(8,120,(96,)).tolist(),'prompt_length':16}
    with torch.autograd.graph.save_on_cpu():
        loss,stats=script('178_train_round40_a').loss_for(student,teacher,row,torch.arange(128),'hidden_kd','cpu')
    loss.backward()
    assert torch.isfinite(loss) and stats['hidden_cosine_loss']>=0
    assert opened.master.grad is not None and opened.master.grad.abs().sum()>0
    assert opened.centers.grad is not None and opened.centers.grad.abs().sum()>0
    with torch.no_grad():opened.master.add_(.2*opened.master.grad.sign())
    closed,fraction=end_block(opened,original)
    assert fraction>0 and closed.centers is opened.centers
    x=torch.randn(2,closed.in_features).bfloat16()
    assert torch.equal(closed(x),torch.nn.functional.linear(x,unpack_entry(closed.entry()),closed.bias))
    print('R40 native smoke PASS: checkpointed hidden-state+KL backward with CPU saved-tensor hooks, master/centroid gradients, changed assignments, exact BF16 export. Not a full4B CUDA capacity test.')

if __name__=='__main__':
    with script('145_smoke_round35').cpu_qwen35_kernels():smoke()
