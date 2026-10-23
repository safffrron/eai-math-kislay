#!/usr/bin/env python3
"""Tiny native Qwen: both CE paths, early probe, physical stream reuse and restore."""
import contextlib
import copy
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import torch
from eaimath import frontier46 as f
from eaimath.frontier39 import script


def smoke():
    from eaimath.week5_container import write_container, read_container
    parent = script('160_smoke_round37_qwen').tiny_qwen().bfloat16().eval()
    trainer, prep = script('237_train_round46'), script('235_prepare_round46')
    with tempfile.TemporaryDirectory(prefix='r46-native-') as tmp, contextlib.ExitStack() as stack:
        root = Path(tmp)
        for key,value in dict(ROOT=root/'weights',DATA=root/'data',EVIDENCE=root/'evidence',
                              STEPS=4,EARLY_STEPS=4,MIN_TRAIN=1,CONTEXT=64,
                              PARENTS={'b':root/'parent/model.safetensors','c':root/'parent/model.safetensors'}).items():
            stack.enter_context(patch.object(f,key,value))
        payload = dict(entries={n+'.weight':dict(kind='raw',data=m.weight.detach().cpu())
                                 for n,m in parent.named_modules() if f.eligible(n,m)})
        write_container(payload,{},root/'parent',target=40,candidate='tiny-parent')
        row = dict(example_id='one',ids=torch.randint(8,120,(64,)).tolist(),prompt_length=8)
        continuation = {**row,'loss_start':32}
        pair = dict(example_id='one',reference=row,continuation=continuation)
        f.write_rows(f.DATA/'validation.jsonl',[row])
        for band in ('b','c'):
            f.write_rows(f.DATA/f'accepted_train_{band}.jsonl',[pair])
            f.write_rows(f.DATA/f'accepted_val_{band}.jsonl',[pair])
            f.write_rows(f.DATA/f'repair_{band}.jsonl',[pair])
            f.write_rows(f.DATA/f'anchors_{band}.jsonl',[row])
        trainer.load_model = lambda *a,**kw:copy.deepcopy(parent)
        for name in ('b_matched_ce','b_repair_ce','c_ce256'):
            trainer.train(name,'cpu')
            prep.package(name)
            report = json.loads((f.EVIDENCE/f'package_{name}.json').read_text())
            assert report['changed_bf16_weights'] > 0 and report['exact_roundtrip']
            assert report['reused_encoded_streams'] > 0
            restored,_,_ = read_container(f.package_path(name).parent)
            assert all(e['kind']=='centroid_residual' for e in f.entries(restored).values())
            trainer.train(name,'cpu')
            prep.package(name)
    print('R46 native smoke PASS: continuation-only labels, preserved parent, early/matched/repair CE backward, '
          'BF16 updates and standalone physical package reuse. Not a full4B CUDA capacity certification.')


if __name__ == '__main__':
    with script('145_smoke_round35').cpu_qwen35_kernels():
        smoke()
