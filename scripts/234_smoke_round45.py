#!/usr/bin/env python3
"""Native tiny-Qwen tests of real R45 train/export paths; no downloads/CUDA claim."""
import contextlib
import copy
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import torch
from eaimath import frontier45 as f
from eaimath.frontier39 import script


def smoke():
    teacher=script('160_smoke_round37_qwen').tiny_qwen().bfloat16().eval()
    teacher.requires_grad_(False)
    parent=copy.deepcopy(teacher)
    with torch.no_grad():
        for n,m in parent.named_modules():
            if f.eligible(n,m):m.weight.mul_(.8)
    trainer=script('231_train_round45')
    with tempfile.TemporaryDirectory(prefix='r45-native-') as tmp,contextlib.ExitStack() as stack:
        root=Path(tmp)
        for key,value in dict(ROOT=root/'weights',DATA=root/'data',EVIDENCE=root/'evidence',SOURCE=root/'teacher',
                              STEPS=4,CONTEXT=64,POSITIONS=8,MIN_REPAIRS=1,
                              PARENTS={'b':root/'parent/model.safetensors'}).items():
            stack.enter_context(patch.object(f,key,value))
        f.PARENTS['b'].parent.mkdir();f.PARENTS['b'].write_bytes(b'parent identity')
        f.atomic_json(f.DATA/'manifest.json',{'test':True})
        row=dict(example_id='one',ids=torch.randint(8,120,(64,)).tolist(),prompt_length=8)
        wrong=dict(prompt_token_ids=row['ids'][:8],generated_token_ids=row['ids'][8:])
        f.write_rows(f.DATA/'repair_b.jsonl',[dict(example_id='one',reference=row,wrong=wrong,teacher_prompt=[20]*12)])
        f.write_rows(f.DATA/'anchors_b.jsonl',[row]);f.write_rows(f.DATA/'validation.jsonl',[row])
        trainer.load_model=lambda path,**kw:copy.deepcopy(teacher if path==str(f.SOURCE) else parent)
        payload={'entries':{n+'.weight':dict(kind='raw',data=m.weight.detach().cpu())
                            for n,m in parent.named_modules() if f.eligible(n,m)}}
        from eaimath import week5_container
        stack.enter_context(patch.object(week5_container,'read_container',side_effect=lambda path:
            (copy.deepcopy(payload),{}, {}) if Path(path)==f.PARENTS['b'].parent else real_read(path)))
        for name in ('b_verified_ce','b_witness_jsd'):
            trainer.train(name,'cpu');trainer.package(name)
            report=json.loads((f.EVIDENCE/f'package_{name}.json').read_text())
            assert report['changed_bf16_weights']>0 and report['exact_roundtrip'] and report['status']=='SIZE_PASS'
            trainer.train(name,'cpu');trainer.package(name)
    print('R45 native smoke PASS: verified CE and privileged-prefix JSD, checkpointed backward, '
          'nonzero BF16 updates, physical export/roundtrip and completed-training reuse. '
          'Not a full4B/16k CUDA capacity certification.')


if __name__=='__main__':
    from eaimath.week5_container import read_container as real_read
    with script('145_smoke_round35').cpu_qwen35_kernels():smoke()
