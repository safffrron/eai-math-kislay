#!/usr/bin/env python3
"""Offline tiny hybrid-Qwen backward/export check, not full-model CUDA certification."""
import copy
import json
from pathlib import Path
import tempfile
import torch
from eaimath import frontier50 as f


def smoke():
    from transformers import Qwen3_5Config,Qwen3_5ForConditionalGeneration,PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from safetensors import safe_open
    from eaimath.pack import pack_tensor
    from eaimath.week5_container import write_container
    from eaimath.frontier38 import make_qlinear
    torch.set_num_threads(4);torch.manual_seed(5001)
    config=Qwen3_5Config(tie_word_embeddings=True,text_config=dict(vocab_size=256,
        hidden_size=128,intermediate_size=256,num_hidden_layers=32,num_attention_heads=4,
        num_key_value_heads=2,head_dim=32,linear_num_key_heads=4,linear_num_value_heads=4,
        linear_key_head_dim=32,linear_value_head_dim=32,
        layer_types=(['linear_attention']*3+['full_attention'])*8,tie_word_embeddings=True),
        vision_config=dict(depth=1,hidden_size=128,intermediate_size=256,num_heads=4,
            out_hidden_size=128,num_position_embeddings=256))
    with tempfile.TemporaryDirectory(prefix='r50-native-') as tmp:
        root=Path(tmp);original=Qwen3_5ForConditionalGeneration(config).bfloat16().eval()
        original.save_pretrained(root/'source')
        tok=PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({str(i):i for i in range(256)},unk_token='0')),
            unk_token='0',bos_token='1',eos_token='2',pad_token='0');tok.save_pretrained(root/'source')
        original=Qwen3_5ForConditionalGeneration.from_pretrained(root/'source',local_files_only=True,dtype=torch.bfloat16).eval()
        ids=torch.tensor([[1,3,4,5,2,7,9,8,6,2]])
        for mode in ('residual','centroids'):
            payload=dict(entries={},aliases={'lm_head.weight':'model.language_model.embed_tokens.weight'})
            for key,value in original.state_dict().items():
                if f.old.old.tensor_role(key)=='excluded' or key=='lm_head.weight':continue
                entry=pack_tensor(value,bits=16)
                if mode=='centroids' and f.old.old.tensor_role(key) in ('mlp','gdn','attention'):
                    layer=original.get_submodule(key.removesuffix('.weight'))
                    entry=make_qlinear(layer,3,group=128).entry()
                    entry=dict(kind='centroid_residual',base=entry,
                        left=torch.randn(value.shape[0],2).bfloat16()*.001,
                        right=torch.randn(2,value.shape[1]).bfloat16()*.001)
                payload['entries'][key]=entry
            parent=root/(mode+'-parent');restored=root/(mode+'-base')
            write_container(payload,f.old.old.assets_from(root/'source'),parent,target=20,candidate='smoke',effort='fast')
            f.old.restore(parent,restored)
            student=Qwen3_5ForConditionalGeneration.from_pretrained(restored,local_files_only=True,dtype=torch.bfloat16).eval()
            student.model.language_model.set_attn_implementation('sdpa')
            with torch.no_grad():before=student(input_ids=ids,use_cache=False).logits
            spec=dict(rank=2 if mode=='residual' else 0)
            modules=f.install(student,spec,payload)
            with torch.no_grad():assert torch.equal(before,student(input_ids=ids,use_cache=False).logits)
            student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});student.train()
            parameters=[p for p in student.parameters() if p.requires_grad]
            opt=torch.optim.AdamW(parameters,lr=.001,weight_decay=0.,foreach=False)
            for step in range(2):
                opt.zero_grad(set_to_none=True)
                pos=torch.tensor([3,5,8]);logits=student(input_ids=ids,use_cache=False,logits_to_keep=pos).logits[0]
                torch.nn.functional.cross_entropy(logits.float(),ids[0,pos+1]).backward()
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters)
                assert sum(float(p.grad.abs().sum()) for p in parameters)>0
                opt.step()
            result=f.export_entries(copy.deepcopy(payload),modules,spec)
            package=root/(mode+'-package');dest=root/(mode+'-reload')
            write_container(result,f.old.old.assets_from(root/'source'),package,target=20,candidate='smoke',effort='fast')
            report=f.old.restore(package,dest);assert not report['reference_model_loaded']
            index=json.loads((dest/'model.safetensors.index.json').read_text())['weight_map']
            for key,entry in result['entries'].items():
                with safe_open(dest/index[key],framework='pt',device='cpu') as handle:
                    assert torch.equal(handle.get_tensor(key),f.decode_entry(entry)),key
            rebuilt=Qwen3_5ForConditionalGeneration.from_pretrained(dest,local_files_only=True,dtype=torch.bfloat16).eval()
            student.eval()
            with torch.no_grad():assert torch.equal(student(input_ids=ids,use_cache=False).logits,rebuilt(input_ids=ids,use_cache=False).logits)
            assert rebuilt.lm_head.weight is rebuilt.model.language_model.embed_tokens.weight
    print('R50 native smoke PASS:200 projections, residual/codebook backward, preserved parent, exact BF16 package/reload/forward. '
        'Tiny CPU only, not full4B long-context CUDA or9B vLLM certification.',flush=True)


if __name__=='__main__':
    with f.script('145_smoke_round35').cpu_qwen35_kernels():smoke()
