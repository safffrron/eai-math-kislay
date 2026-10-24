#!/usr/bin/env python3
"""Native tiny-Qwen two-wave RL/CE backward, residual resume and exact physical export."""
import contextlib
import copy
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import torch
import torch.nn.functional as F
from eaimath import frontier47 as f
from eaimath.frontier39 import script


def smoke():
    from eaimath.week5_container import write_container,read_container
    from eaimath.week5_restore import decode_entry
    parent=script('160_smoke_round37_qwen').tiny_qwen().bfloat16().eval()
    trainer,prep=script('244_train_round47'),script('242_prepare_round47')
    with tempfile.TemporaryDirectory(prefix='r47-native-') as tmp,contextlib.ExitStack() as stack:
        root=Path(tmp)
        for key,value in dict(ROOT=root/'weights',DATA=root/'data',EVIDENCE=root/'evidence',POSITIONS=12,
            CONTEXT=64,MIN_GROUPS=1,PARENTS={'b':root/'parent/model.safetensors','c':root/'parent/model.safetensors'}).items():
            stack.enter_context(patch.object(f,key,value))
        state={n+'.weight':dict(kind='raw',data=m.weight.detach().cpu()) for n,m in parent.named_modules() if f.eligible(n,m)}
        write_container(dict(entries=state),{},root/'parent',target=40,candidate='tiny-parent')
        trainer.load_model=lambda *a,**kw:copy.deepcopy(parent)
        for wave in (1,2):
            behavior=copy.deepcopy(parent)
            if wave>1:
                payload,_,_=read_container(f.package_path('b_rl_w1').parent)
                with torch.no_grad():
                    for n,e in f.entries(payload).items():behavior.get_parameter(n).copy_(decode_entry(e))
            rows=[]
            for i in range(2):
                samples=[]
                for j in range(4):
                    row=dict(ids=torch.randint(8,120,(64,)).tolist(),prompt_length=8)
                    pos=f.sites(row,wave*100+i*4+j)
                    ids=torch.tensor(row['ids'])[None]
                    with torch.no_grad():old=-F.cross_entropy(behavior(input_ids=ids,use_cache=False,logits_to_keep=pos).logits[0].float(),ids[0,pos+1],reduction='none')
                    samples.append(dict(**row,positions=pos.tolist(),old_logps=old.tolist(),reward=j%2,finished=True))
                rows.append(dict(example_id=str(i),reference=row,samples=samples))
            f.write_rows(f.DATA/f'selected_b_w{wave}.jsonl',rows)
            if wave==1:firstrows=copy.deepcopy(rows)
            for arm in ('b_rl','b_ce'):
                trainer.train(arm,wave,'cpu');name=f.candidate(arm,wave);prep.package(name)
                report=json.loads((f.EVIDENCE/f'package_{name}.json').read_text())
                assert report['exact_roundtrip'] and report['reused_encoded_streams']>0
                assert report['changed_bf16_weights']>0
                payload,_,_=read_container(f.package_path(name).parent)
                factors=torch.load(f.ROOT/'learning'/name/'factors.pt',weights_only=False)['factors']
                for n,pair in factors.items():
                    expected=(state[n+'.weight']['data'].float()+pair['left'].float()@pair['right'].float()).bfloat16()
                    assert torch.equal(expected,decode_entry(f.entries(payload)[n+'.weight']))
                trainer.train(arm,wave,'cpu');prep.package(name)
        f.write_rows(f.DATA/'selected_c_w1.jsonl',firstrows)
        trainer.train('c_rl',1,'cpu');prep.package('c_rl_w1')
        c_report=json.loads((f.EVIDENCE/'package_c_rl_w1.json').read_text())
        assert c_report['exact_roundtrip'] and c_report['changed_bf16_weights']>0
    print('R47 native smoke PASS: real policy-gradient backward, reference-only mode, two-wave optimizer continuation, '
          'matched CE, both residual ranks and BF16-exact standalone exports. Not a full4B CUDA or vLLM rollout capacity certification.')


if __name__=='__main__':
    with script('145_smoke_round35').cpu_qwen35_kernels():smoke()
