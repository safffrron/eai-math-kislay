#!/usr/bin/env python3
"""Small native-Qwen backward/export test; no checkpoint or dataset download."""
import copy
import torch
from eaimath.frontier39 import script, trainable_linear, unpack, selected_positions, supervision
from eaimath.frontier38 import make_qlinear,eligible,set_module,levels_for


def smoke():
    torch.set_num_threads(2)
    torch.manual_seed(39)
    for levels in (3,8):
        linear=torch.nn.Linear(32,16,bias=False).bfloat16()
        entry=make_qlinear(linear,levels,group=16).entry()
        layer=trainable_linear(linear,entry,rank=4)
        with torch.no_grad():
            layer.left.normal_(std=.01)
        x=torch.randn(3,32).bfloat16()
        expected=torch.nn.functional.linear(x,unpack(layer.entry()))
        assert torch.equal(layer(x),expected),'CPU merged BF16 export mismatch'
        layer(x).float().square().mean().backward()
        assert layer.left.grad.abs().sum()>0 and layer.right.grad.abs().sum()>0
        assert layer.base.centers.grad.abs().sum()>0
    positions=selected_positions(600,80,256)
    assert len(positions)==256 and positions[0]>=79 and positions[-1]==598
    record=supervision([1,2],list(range(3,400)),set(range(500)),256,500)
    assert record['positions'][0]>=1 and record['targets'][-1]==399
    teacher=script('160_smoke_round37_qwen').tiny_qwen().bfloat16()
    teacher.requires_grad_(False)
    student=copy.deepcopy(teacher)
    names=[n for n,m in student.named_modules() if eligible(n,m)]
    for name in names:
        linear=student.get_submodule(name)
        entry=make_qlinear(linear,levels_for(name,(3,3,8)),group=16).entry()
        set_module(student,name,trainable_linear(linear,entry,4 if 'linear_attn' in name else 0))
    student.train()
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    row={'ids':torch.randint(8,120,(96,)).tolist(),'prompt_length':16}
    loss,stats=script('170_train_round39_a').loss_for(student,teacher,row,torch.arange(128),96,True,'cpu')
    assert torch.isfinite(loss) and stats['complete'] and stats['ce']>0
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in student.parameters() if p.grad is not None)
    assert any('left' in n and p.grad is not None and p.grad.abs().sum()>0 for n,p in student.named_parameters())
    from peft import LoraConfig,get_peft_model
    from eaimath.peft_compat import prepare_dense_lora_dispatch
    from eaimath.frontier37 import target_modules
    base=copy.deepcopy(teacher)
    prepare_dense_lora_dispatch(base)
    adapted=get_peft_model(base,LoraConfig(r=8,lora_alpha=8,task_type='CAUSAL_LM',target_modules=target_modules('all')))
    adapted.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    adapted.train()
    adapted.r38_keep=torch.arange(128)
    record=supervision([8]*16,[12]*140,set(range(128)),128,256)
    loss=script('164_train_round38_b').record_loss(adapted,record,'cpu')
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in adapted.parameters() if p.requires_grad)
    print('R39 smoke PASS: residual/centroid gradients, merged BF16 export, native 3-GDN+attention checkpointed KL+CE, complete-prefix PEFT backward, causal completion/EOS positions. Not a 4B CUDA memory test.')


if __name__=='__main__':
    with script('145_smoke_round35').cpu_qwen35_kernels():
        smoke()
