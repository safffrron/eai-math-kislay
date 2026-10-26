#!/usr/bin/env python3
"""Disposable native32-layer Qwen: source->upstream->package->offline BF16 parity."""
import contextlib
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import torch
from eaimath import frontier48 as f
from eaimath.frontier39 import script


def smoke():
    from transformers import Qwen3_5Config,Qwen3_5ForConditionalGeneration,PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from eaimath.week5_container import read_container,write_container
    from eaimath.week5_restore import decode_entry
    from safetensors import safe_open
    torch.set_num_threads(4);torch.manual_seed(4801)
    config=Qwen3_5Config(tie_word_embeddings=True,text_config=dict(vocab_size=256,hidden_size=128,intermediate_size=256,
        num_hidden_layers=32,num_attention_heads=4,num_key_value_heads=2,head_dim=32,
        linear_num_key_heads=4,linear_num_value_heads=4,linear_key_head_dim=32,linear_value_head_dim=32,
        layer_types=(['linear_attention']*3+['full_attention'])*8,tie_word_embeddings=True),
        vision_config=dict(depth=1,hidden_size=128,intermediate_size=256,num_heads=4,
                           out_hidden_size=128,num_position_embeddings=256))
    with tempfile.TemporaryDirectory(prefix='r48-native-') as tmp,contextlib.ExitStack() as stack:
        root=Path(tmp)
        for key,value in dict(ROOT=root/'weights',DATA=root/'data',SOURCE=root/'source',EVIDENCE=root/'evidence').items():
            stack.enter_context(patch.object(f,key,value))
        model=Qwen3_5ForConditionalGeneration(config).bfloat16().eval()
        model.save_pretrained(f.SOURCE)
        tokenizer=PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({str(i):i for i in range(256)},unk_token='0')),
            unk_token='0',bos_token='1',eos_token='2',pad_token='0')
        tokenizer.save_pretrained(f.SOURCE)
        f.atomic_json(f.DATA/'manifest.json',dict(source_sha256={p:f.sha(p) for p in f.source_identity(f.SOURCE)}))
        f.write_rows(f.DATA/'calibration.jsonl',[])
        quantize=f.quantize_upstream
        stack.enter_context(patch.object(f,'quantize_upstream',lambda w,m,b,g,d:quantize(w,m,b,g,'cpu')))
        builder=script('250_build_round48')
        for name in ('hqq_b','sinq_c'):
            builder.main(name);builder.main(name)
            package=f.ROOT/'packages'/name;out=root/('restored_'+name)
            report=f.restore(package,out)
            payload,_,_=read_container(package)
            index=json.loads((out/'model.safetensors.index.json').read_text())['weight_map']
            for key,entry in payload['entries'].items():
                expected=f.decode_upstream(entry) if entry['kind']=='r48_upstream' else decode_entry(entry)
                with safe_open(out/index[key],framework='pt',device='cpu') as handle:
                    assert torch.equal(handle.get_tensor(key),expected),key
            restored=Qwen3_5ForConditionalGeneration.from_pretrained(out,local_files_only=True,dtype=torch.bfloat16)
            assert restored.lm_head.weight is restored.model.language_model.embed_tokens.weight
            assert report['reference_model_loaded'] is False
        # Exercise the new codec kinds through the SAME physical container and
        # offline writer, not only their individual arithmetic functions.
        from eaimath import trellis48,author48
        keys=[k for k in payload['entries'] if f.tensor_role(k) in ('mlp','gdn','attention')][:3]
        expected={}
        with patch.object(torch._dynamo.config,'disable',True):
            w=f.decode_upstream(payload['entries'][keys[0]])
            entry,_=trellis48.quantize(w,torch.eye(w.shape[1]),3,8,4801,'cpu')
        payload['entries'][keys[0]]=entry;expected[keys[0]]=trellis48.decode(entry)
        m,n=payload['entries'][keys[1]]['shape']
        entry=dict(kind='r48_nvfp4',packed=torch.randint(0,256,(m,n//2),dtype=torch.uint8),
            shape=[m,n],group=16,scale_bytes=torch.full((m,n//16),.015625).to(torch.float8_e4m3fn).view(torch.uint8),
            global_scale=torch.tensor([1.]))
        payload['entries'][keys[1]]=entry;expected[keys[1]]=author48.decode(entry)
        m,n=payload['entries'][keys[2]]['shape']
        entry=dict(kind='r48_ct_int4',packed=torch.randint(-2**31,2**31-1,(m,n//8),dtype=torch.int32),
            shape=[m,n],group=32,scale=torch.full((m,n//32),.015625,dtype=torch.bfloat16))
        payload['entries'][keys[2]]=entry;expected[keys[2]]=author48.decode(entry)
        package=f.ROOT/'packages'/'codec_bridge';out=root/'codec_bridge_restore'
        write_container(payload,f.assets_from(f.SOURCE),package,target=40,candidate='codec_bridge',effort='fast')
        f.restore(package,out)
        index=json.loads((out/'model.safetensors.index.json').read_text())['weight_map']
        for key,value in expected.items():
            with safe_open(out/index[key],framework='pt',device='cpu') as handle:
                assert torch.equal(handle.get_tensor(key),value),key
        restored=Qwen3_5ForConditionalGeneration.from_pretrained(out,local_files_only=True,dtype=torch.bfloat16).eval()
        with torch.no_grad():
            assert torch.isfinite(restored(input_ids=torch.tensor([[1,2,3,4]]),use_cache=False).logits).all()
    print('R48 native smoke PASS:24GDN+8attention layers,200 compressed projections,exact packaged/offline BF16 '
          'weights,tied embeddings,local HF reload,resume; QTIP/NVFP4/INT4 export and native forward. '
          'Tiny CPU model, NOT full4B CUDA/vLLM certification.')


if __name__=='__main__':
    with script('145_smoke_round35').cpu_qwen35_kernels():smoke()
    f.atomic_json(f.SETUP_RECEIPT,f.setup_identity())
    print(f'R48 setup/native smoke complete: {f.SETUP_RECEIPT}',flush=True)
