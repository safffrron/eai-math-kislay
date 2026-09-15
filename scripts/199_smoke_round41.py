#!/usr/bin/env python3
"""Tiny native Qwen backward/export tests; no downloads or full4B capacity claim."""
import copy
import torch
from eaimath.frontier41 import *
from eaimath.frontier38 import eligible,make_qlinear,make_centroid_linear,set_module,levels_for


def smoke():
    torch.set_num_threads(2);torch.manual_seed(41)
    teacher=script('160_smoke_round37_qwen').tiny_qwen().bfloat16();teacher.requires_grad_(False);teacher.eval()
    student=copy.deepcopy(teacher)
    for n,m in list(student.named_modules()):
        if eligible(n,m):set_module(student,n,make_centroid_linear(m,make_qlinear(m,levels_for(n,(3,3,8)),group=16).entry()))
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});student.train()
    trainer=script('195_train_round41');row=dict(ids=torch.randint(8,120,(96,)).tolist(),prompt_length=16)
    for arm in A_ARMS:
        student.zero_grad(set_to_none=True)
        with torch.autograd.graph.save_on_cpu():loss,stats=trainer.loss_for(student,teacher,row,SPECS[arm],'cpu')
        loss.backward()
        assert torch.isfinite(loss) and any(p.grad is not None and p.grad.abs().sum()>0 for p in student.parameters())
        if arm=='a_hidden8':assert stats['hidden']>0
        if arm=='a_relation8':assert stats['relation']>0
    from peft import LoraConfig,get_peft_model
    from eaimath.frontier37 import target_modules
    from eaimath.peft_compat import prepare_dense_lora_dispatch
    from eaimath.week5_restore import decode_entry
    base=copy.deepcopy(teacher);prepare_dense_lora_dispatch(base)
    b=get_peft_model(base,LoraConfig(r=B_RANK,lora_alpha=B_RANK,lora_dropout=0.,bias='none',task_type='CAUSAL_LM',
        target_modules=target_modules('all'),exclude_modules=r'.*(visual|mtp).*'))
    b.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});b.train()
    with torch.autograd.graph.save_on_cpu():loss,_=trainer.loss_for(b,teacher,row,SPECS['b_uniform'],'cpu')
    loss.backward()
    optimizer=torch.optim.SGD([p for p in b.parameters() if p.requires_grad],lr=.01);optimizer.step()
    payload={'entries':{}};expected={}
    for n,m in b.base_model.model.named_modules():
        if not hasattr(m,'lora_A') or 'default' not in m.lora_A:continue
        key=n+'.weight';w=m.base_layer.weight.detach().cpu()
        payload['entries'][key]={'kind':'raw','data':w}
        expected[key]=(w.float()+m.lora_B['default'].weight.detach().float()@m.lora_A['default'].weight.detach().float()).bfloat16()
    # pack.raw uses a tensor field named data; assert against the real decoder.
    for field in ('entries','state_dict'):
        result=trainer.export_lora_payload(b,{field:copy.deepcopy(payload['entries'])})
        for key,value in expected.items():assert torch.equal(decode_entry(result[field][key]),value)
    print('R41 native smoke PASS: four full-vocabulary A losses/backward, relational gradient, PEFT B backward, exact FP32-factor/BF16 reconstruction. Not a full4B CUDA capacity test.')


if __name__=='__main__':
    with script('145_smoke_round35').cpu_qwen35_kernels():smoke()
