#!/usr/bin/env python3
"""Native CPU roundtrip/backward/resume; optional real CUDA numerical smoke."""
import argparse
from pathlib import Path
import tempfile
import torch
from eaimath import frontier52 as f
from eaimath.entropy52 import encode_integers,decode_integers,water_fit,hptq_fit,decode


def codec_smoke():
    import numpy as np
    # Fail on the real codec boundary before expensive native/model smoke.
    matrix=torch.tensor([[0,-3,2,0],[2,0,-3,2]],dtype=torch.int32)
    for values in (matrix,matrix.T,matrix[:,::2],matrix.reshape(2,2,2),torch.zeros(3,4,dtype=torch.int32)):
        assert torch.equal(decode_integers(encode_integers(values)),values)
    print(f'R52 ANS codec PASS: NumPy {np.__version__}; matrix/strided/3D/constant exact roundtrips.',flush=True)


def cuda_smoke():
    if not torch.cuda.is_available():raise RuntimeError('CUDA smoke requested without CUDA')
    torch.set_num_threads(4);torch.manual_seed(5201)
    torch.backends.cuda.matmul.allow_tf32=False
    x=torch.randn(384,128,device='cuda');h=x.T@x/len(x);w=torch.randn(128,128,device='cuda')*.02
    reports={}
    for method in ('water','water_drift','hptq'):
        if method=='water_drift':
            student=x+.01*torch.randn_like(x)
            e,r=water_fit(w,h,2.,student_h=student.T@student/len(x),cross=x.T@student/len(x))
        elif method=='water':e,r=water_fit(w,h,2.)
        else:e,r=hptq_fit(w,h,2.)
        assert decode(e).shape==w.shape and torch.isfinite(decode(e)).all()
        reports[method]=r
    f.atomic_json(Path('.work/r52/cuda-pass.json'),dict(code=f.code_identity(),device=torch.cuda.get_device_name(),reports=reports))
    print('R52 real CUDA numerical cores PASS. Not a full4B CUDA training/capacity certification.',flush=True)


def smoke():
    codec_smoke()
    from transformers import Qwen3_5Config,Qwen3_5ForConditionalGeneration,PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from eaimath import frontier48 as architecture
    from eaimath.pack import pack_tensor
    from eaimath.week5_container import write_container,read_container
    from eaimath.ptq52 import fit_best
    torch.set_num_threads(4);torch.manual_seed(5201)
    w=torch.randn(16,32).bfloat16();h=torch.eye(32)
    e,r=water_fit(w,h,2.);assert torch.isfinite(decode(e)).all()
    e,r=fit_best(w,h,2,epochs=1,steps=2,beam=2,group=8,nbits=3,kmeans_steps=3,points=8)
    assert r['exported_bf16_mse']<=r['initial_bf16_mse']
    config=Qwen3_5Config(tie_word_embeddings=True,text_config=dict(vocab_size=256,
        hidden_size=128,intermediate_size=256,num_hidden_layers=32,num_attention_heads=4,num_key_value_heads=2,
        head_dim=32,linear_num_key_heads=4,linear_num_value_heads=4,linear_key_head_dim=32,linear_value_head_dim=32,
        layer_types=(['linear_attention']*3+['full_attention'])*8,tie_word_embeddings=True),
        vision_config=dict(depth=1,hidden_size=128,intermediate_size=256,num_heads=4,out_hidden_size=128,num_position_embeddings=256))
    with tempfile.TemporaryDirectory(prefix='r52-native-') as tmp:
        root=Path(tmp);source=root/'source';model=Qwen3_5ForConditionalGeneration(config).bfloat16().eval();model.save_pretrained(source)
        tok=PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({str(i):i for i in range(256)},unk_token='0')),
            unk_token='0',bos_token='1',eos_token='2',pad_token='0');tok.save_pretrained(source)
        payload=dict(entries={},aliases={'lm_head.weight':'model.language_model.embed_tokens.weight'});count=0
        for key,value in model.state_dict().items():
            role=architecture.tensor_role(key)
            if role=='excluded' or key=='lm_head.weight':continue
            entry=pack_tensor(value,bits=16)
            if role in ('mlp','gdn','attention'):
                count+=1;m,n=value.shape;scale=torch.tensor(.01)
                integers=encode_integers((value.float()/scale).round())
                if count%2:entry=dict(kind='r52_hptq',shape=[m,n],integers=integers,scales=scale.expand(m,1).clone(),group=n)
                else:entry=dict(kind='r52_water',shape=[m,n],integers=integers,t=torch.ones(m),g=torch.ones(n),alpha=scale.expand(n).clone(),live_columns=torch.arange(n).int())
            payload['entries'][key]=entry
        assert count==200
        # Exercise the actual Bucket B deletion path on one strided QTIP gate
        # through packing, training, offline restore and native HF reload.
        key=next(k for k in payload['entries'] if k.endswith('.mlp.gate_proj.weight'))
        m,n=model.state_dict()[key].shape
        payload['entries'][key]=dict(kind='r48_qtip',shape=[m,n],bits=3,window=12,
            packed=torch.randint(-32768,32767,(m*n//256,48),dtype=torch.int16),
            scale=torch.tensor(.02),su=torch.ones(n,dtype=torch.int8),sv=torch.ones(m,dtype=torch.int8),
            had_left=None,had_right=None)
        assets=architecture.assets_from(source);parent=root/'parent';restored=root/'restored'
        write_container(payload,assets,parent,target=20,candidate='native',effort='fast')
        report=f.restore(parent,restored);assert not report['reference_model_loaded']
        loaded=Qwen3_5ForConditionalGeneration.from_pretrained(restored,local_files_only=True,dtype=torch.bfloat16).eval()
        for key,e in payload['entries'].items():assert torch.equal(loaded.state_dict()[key],f.decode_entry(e)),key
        assert loaded.lm_head.weight is loaded.model.language_model.embed_tokens.weight
        keys=('ROOT','DATA','EVIDENCE','SOURCE','ACCUM','TRAJECTORIES','ARMS')
        prior={k:getattr(f,k) for k in keys}
        try:
            f.ROOT=root/'work';f.DATA=root/'data';f.EVIDENCE=root/'evidence';f.SOURCE=source;f.ACCUM=1
            specs={'b_delete':dict(parent='b_parent',method='deletion',objective='ce_anchor',steps=[1,2],lr=1e-4),
                'b_output':dict(parent='b_parent',method='last_block',objective='source_kl',depth=1,steps=[1,2],lr=3e-5)}
            f.TRAJECTORIES=specs;f.ARMS={f'{n}_s{s}':dict(v,trajectory=n,step=s,band='b') for n,v in specs.items() for s in v['steps']}
            f.atomic_json(f.DATA/'parents.json',dict(b_parent=dict(path=str(parent))))
            rows=[dict(problem='tiny smoke',ids=[1,3,4,5,2,7,9,8,6,2],prompt_length=3)]*4
            f.write_rows(f.DATA/'train.jsonl',rows);f.write_rows(f.DATA/'validation.jsonl',rows)
            trainer=f.script('284_train_round52')
            for name in specs:
                trainer.train(name,'cpu',1)
                assert (f.ROOT/'learning'/name/'resume.pt').exists()
                trainer.train(name,'cpu',2)
                assert not (f.ROOT/'learning'/name/'resume.pt').exists()
                for step in (1,2):
                    p=f.package(f'{name}_s{step}');export,_,_=read_container(p)
                    out=root/(name+str(step));f.restore(p,out)
                    restored_model=Qwen3_5ForConditionalGeneration.from_pretrained(out,local_files_only=True,dtype=torch.bfloat16)
                    for key,e in export['entries'].items():assert torch.equal(restored_model.state_dict()[key],f.decode_entry(e)),key
                trainer.train(name,'cpu',2)  # Finished resume is receipt-only.
        finally:
            for k,v in prior.items():setattr(f,k,v)
    print('R52 native CPU PASS:32 layers/200 projections including a QTIP gate, offline BF16 reload, deletion/output-KL backward, staged optimizer resume, charged standalone exports. No full4B CUDA capacity claim.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cuda',action='store_true');args=p.parse_args()
    cuda_smoke() if args.cuda else smoke()
