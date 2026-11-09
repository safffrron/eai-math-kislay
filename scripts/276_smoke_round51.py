#!/usr/bin/env python3
"""Tiny native Qwen GDN/full-attention backward and exact offline export."""
import copy
import json
from pathlib import Path
import tempfile
import torch
from eaimath import frontier51 as f
from eaimath.learning51 import completion_loss


def smoke():
    from transformers import Qwen3_5Config,Qwen3_5ForConditionalGeneration,PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from safetensors import safe_open
    from eaimath.pack import pack_tensor
    from eaimath.week5_container import write_container
    from eaimath.frontier38 import make_qlinear
    torch.set_num_threads(4);torch.manual_seed(5101)
    config=Qwen3_5Config(tie_word_embeddings=True,text_config=dict(vocab_size=256,
        hidden_size=128,intermediate_size=256,num_hidden_layers=32,num_attention_heads=4,
        num_key_value_heads=2,head_dim=32,linear_num_key_heads=4,linear_num_value_heads=4,
        linear_key_head_dim=32,linear_value_head_dim=32,
        layer_types=(['linear_attention']*3+['full_attention'])*8,tie_word_embeddings=True),
        vision_config=dict(depth=1,hidden_size=128,intermediate_size=256,num_heads=4,
            out_hidden_size=128,num_position_embeddings=256))
    with tempfile.TemporaryDirectory(prefix='r51-native-') as tmp:
        root=Path(tmp);original=Qwen3_5ForConditionalGeneration(config).bfloat16().eval()
        original.save_pretrained(root/'source')
        tok=PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({str(i):i for i in range(256)},unk_token='0')),
            unk_token='0',bos_token='1',eos_token='2',pad_token='0');tok.save_pretrained(root/'source')
        ids=torch.tensor([1,3,4,5,2,7,9,8,6,2]);positions=torch.arange(2,len(ids)-1)
        assets=f.old.old.old.assets_from(root/'source')
        for method in ('centroids','residual','trellis','additive','affine'):
            payload=dict(entries={},aliases={'lm_head.weight':'model.language_model.embed_tokens.weight'})
            for key,value in original.state_dict().items():
                role=f.old.old.old.tensor_role(key)
                if role=='excluded' or key=='lm_head.weight':continue
                entry=pack_tensor(value,bits=16)
                if role in ('mlp','gdn','attention'):
                    if method=='centroids':
                        entry=make_qlinear(original.get_submodule(key.removesuffix('.weight')),3,group=128).entry()
                        entry=dict(kind='centroid_residual',base=entry,left=torch.randn(value.shape[0],2).bfloat16()*.001,
                            right=torch.randn(2,value.shape[1]).bfloat16()*.001)
                    elif method=='trellis':
                        m,n=value.shape
                        def small_factor(size):
                            while size%2==0:size//=2
                            # Synthetic orthogonal factor for tiny GDN's3x
                            # dimension. Real parents retain upstream factors.
                            return None if size==1 else torch.eye(size)*size**.5
                        entry=dict(kind='r48_qtip',shape=[m,n],bits=3,window=16,
                            packed=torch.randint(-32768,32767,(m*n//256,48),dtype=torch.int16),scale=torch.tensor(.02),
                            su=torch.ones(n,dtype=torch.int8),sv=torch.ones(m,dtype=torch.int8),had_left=small_factor(n),had_right=small_factor(m))
                        # Exercise rebase on a future R50 residual parent too.
                        entry=dict(kind='centroid_residual',base=entry,left=torch.randn(m,2).bfloat16()*.001,
                            right=torch.randn(2,n).bfloat16()*.001)
                    elif method=='additive':
                        m,n=value.shape
                        entry=dict(kind='r51_aqlm',shape=[m,n],group=16,
                            codes=torch.randint(0,256,(m,n//16,3),dtype=torch.uint8),
                            codebooks=(torch.randn(3,256,16)*.01).bfloat16(),scales=torch.ones(m).bfloat16())
                    elif method=='affine':
                        from eaimath.block51 import affine_linear
                        entry=affine_linear(original.get_submodule(key.removesuffix('.weight')),bits=3).entry()
                payload['entries'][key]=entry
            parent=root/(method+'-parent');base=root/(method+'-base')
            write_container(payload,assets,parent,target=20,candidate='smoke',effort='fast')
            f.restore(parent,base)
            student=Qwen3_5ForConditionalGeneration.from_pretrained(base,local_files_only=True,dtype=torch.bfloat16).eval()
            student.model.language_model.set_attn_implementation('sdpa')
            with torch.no_grad():before=student(input_ids=ids[None],use_cache=False).logits
            spec=dict(method=method,protected=method=='centroids')
            modules,protected=f.install(student,spec,payload)
            if method=='trellis':
                assert all(module.weight().is_contiguous() for module in modules.values())
            with torch.no_grad():assert torch.equal(before,student(input_ids=ids[None],use_cache=False).logits),method
            student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});student.train()
            parameters=[p for p in student.parameters() if p.requires_grad]
            optimizer=torch.optim.AdamW(parameters,lr=.002,weight_decay=0.,foreach=False)
            for step in range(2):
                optimizer.zero_grad(set_to_none=True)
                hidden=student.model.language_model(input_ids=ids[None],use_cache=False).last_hidden_state[0]
                loss=completion_loss(hidden,student.lm_head.weight,ids,positions,chunk=3)
                loss.backward()
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters),method
                assert sum(float(p.grad.abs().sum()) for p in parameters)>0
                optimizer.step()
            exported=f.export_entries(copy.deepcopy(payload),modules,protected,spec)
            package=root/(method+'-package');restored=root/(method+'-restored')
            write_container(exported,assets,package,target=20,candidate='smoke',effort='fast')
            report=f.restore(package,restored);assert not report['reference_model_loaded']
            index=json.loads((restored/'model.safetensors.index.json').read_text())['weight_map']
            for key,entry in exported['entries'].items():
                with safe_open(restored/index[key],framework='pt',device='cpu') as handle:
                    assert torch.equal(handle.get_tensor(key),f.decode_entry(entry)),key
            rebuilt=Qwen3_5ForConditionalGeneration.from_pretrained(restored,local_files_only=True,dtype=torch.bfloat16).eval()
            rebuilt.model.language_model.set_attn_implementation('sdpa');student.eval()
            with torch.no_grad():assert torch.equal(student(input_ids=ids[None],use_cache=False).logits,
                rebuilt(input_ids=ids[None],use_cache=False).logits),method
            assert rebuilt.lm_head.weight is rebuilt.model.language_model.embed_tokens.weight
            print('[R51 native] '+method+' backward and BF16 reload PASS',flush=True)
        # Exercise the real trainer's state/save/export/restart path, not just
        # hand-written optimization. Temporary config only, restored afterward.
        keys=('ROOT','DATA','EVIDENCE','STEPS','ACCUM','TRAJECTORIES','ARMS')
        prior={k:getattr(f,k) for k in keys}
        try:
            f.ROOT=root/'trainer';f.DATA=root/'data';f.EVIDENCE=root/'evidence';f.STEPS=(1,2);f.ACCUM=1
            spec=dict(f.TRAJECTORIES['b_dense8k'])
            f.TRAJECTORIES={'b_smoke':spec};f.ARMS={f'b_smoke_s{s}':dict(spec,trajectory='b_smoke',step=s) for s in f.STEPS}
            f.atomic_json(f.DATA/'parents.json',dict(b_parent=dict(path=str(root/'residual-parent'),
                sha256=f.sha(root/'residual-parent'/'model.safetensors'))))
            row=dict(ids=ids.tolist(),prompt_length=3,example_id='tiny')
            f.write_rows(f.DATA/'train.jsonl',[row,dict(row,example_id='tiny2')])
            f.write_rows(f.DATA/'validation.jsonl',[dict(row,example_id='validation')])
            f.atomic_json(f.DATA/'manifest.json',dict(tiny=True))
            trainer=f.script('272_train_round51');trainer.train('b_smoke','cpu',until_step=1)
            assert f.build_receipt('b_smoke_s1') and not f.build_receipt('b_smoke_s2')
            trainer.train('b_smoke','cpu',until_step=2)
            assert all(f.build_receipt(f'b_smoke_s{s}') for s in f.STEPS)
            saved=torch.load(f.ROOT/'learning/b_smoke/resume.pt',map_location='cpu',weights_only=False)
            assert saved['step']==2 and saved['direct_labels']==2*(len(ids)-3)
            trainer.train('b_smoke','cpu')  # completed exports are reused
            print('[R51 native] actual trainer state/publication/reuse PASS',flush=True)
            spec=dict(f.TRAJECTORIES['b_smoke'],parent_kl=1.,anchor_positions=4)
            f.TRAJECTORIES['b_trustsmoke']=spec
            f.ARMS.update({f'b_trustsmoke_s{s}':dict(spec,trajectory='b_trustsmoke',step=s) for s in f.STEPS})
            trainer.train('b_trustsmoke','cpu',until_step=1)
            trainer.train('b_trustsmoke','cpu',until_step=2)
            report=f.build_receipt('b_trustsmoke_s2')['training']
            assert report['parent_anchor_labels']==8
            assert report['history'][0]['parent_kl']<1e-5 and report['history'][1]['parent_kl']>=-1e-5
            assert report['initialization']['parent_to_wrapped_kl']<1e-5
            print('[R51 native] full-hybrid parent-KL trainer/staged resume PASS',flush=True)
            spec=dict(f.TRAJECTORIES['b_smoke'],method='pv',lr=1e-4)
            f.TRAJECTORIES['b_pvsmoke']=spec
            f.ARMS.update({f'b_pvsmoke_s{s}':dict(spec,trajectory='b_pvsmoke',step=s) for s in f.STEPS})
            f.atomic_json(f.DATA/'parents.json',dict(b_parent=dict(path=str(root/'additive-parent'),
                sha256=f.sha(root/'additive-parent'/'model.safetensors'))))
            trainer.train('b_pvsmoke','cpu')
            assert f.build_receipt('b_pvsmoke_s2')['training']['discrete_updates']==400
            assert not (f.ROOT/'learning/b_pvsmoke/resume.pt').exists()
            trainer.train('b_pvsmoke','cpu')
            print('[R51 native] actual200-projection PV trainer/exports/completed cache retirement PASS',flush=True)
        finally:
            for k,value in prior.items():setattr(f,k,value)
        # Actual native four-layer window, includes GDN and full attention,
        # small BF16 parameters, export, resume from a completed window.
        from eaimath.week5_container import read_container
        from eaimath.model import load_model
        builder=f.script('278_build_round51_blocks')
        row=dict(ids=ids.tolist(),prompt_length=3)
        for band,method in (('a','centroids'),('b','affine')):
            student=load_model(str(root/(method+'-base')),device='cpu',multimodal=True).eval().requires_grad_(False)
            teacher=copy.deepcopy(original).eval().requires_grad_(False)
            for model in (student,teacher):model.model.language_model.set_attn_implementation('sdpa')
            payload,_,_=read_container(root/(method+'-parent'),workers=1)
            spec=dict(f.BUILDS[band+'_block4'],epochs=1)
            path=root/(band+'-blocks');path.mkdir()
            r=builder.fit_window(student,teacher,payload['entries'],[row],[row],0,4,spec,path,'cpu')
            assert r['report']['trained_full_weight_parameters']>0 and r['report']['compressed_projections']==25
            assert r['report']['protected_tensors']>0
            for n,e in r['entries'].items():assert torch.equal(student.get_parameter(n),f.decode_entry(e)),n
            r2=builder.fit_window(student,teacher,payload['entries'],[row],[row],0,4,spec,path,'cpu')
            assert r2['report']==r['report']
            print('[R51 native] '+band+' full four-layer Block-AP/export/reuse PASS',flush=True)
    print('R51 native smoke PASS: dense CE,200-projection PV,affine/additive/LUT gradients,full native block QAT,protected dynamics,offline export. '
          'Tiny CPU model; NOT full4B CUDA/30k capacity certification.',flush=True)


if __name__=='__main__':
    with f.script('145_smoke_round35').cpu_qwen35_kernels():smoke()
