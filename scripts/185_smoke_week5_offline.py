#!/usr/bin/env python3
"""Tiny native Qwen proof of offline restoration; not a full-model vLLM test."""
import importlib.util
import json
import os
import tempfile
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'


def script(name):
    spec = importlib.util.spec_from_file_location(name, Path('scripts')/(name+'.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast, Qwen3_5ForConditionalGeneration
    from eaimath.week5_container import write_container
    from eaimath.week5_restore import reconstruct, decode_entry
    from eaimath.frontier38 import make_qlinear, unpack_entry
    from eaimath.artifact import unpack_gptq_entry
    from eaimath.frontier35 import exact_rounding_entry
    torch.set_num_threads(2)
    torch.manual_seed(5005)
    with script('145_smoke_round35').cpu_qwen35_kernels(), tempfile.TemporaryDirectory(prefix='week5-native-') as root:
        root = Path(root)
        model = script('160_smoke_round37_qwen').tiny_qwen().bfloat16()
        model.config.tie_word_embeddings=True
        model.config.text_config.tie_word_embeddings=True
        model.tie_weights()
        with torch.no_grad():model.get_input_embeddings().weight[64:].zero_()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(
            WordLevel({str(i):i for i in range(128)}, unk_token='0')),
            unk_token='0', pad_token='0', eos_token='2')
        tokenizer.chat_template = "{% for message in messages %}{{ message['content'] }}{% endfor %}"
        source = root/'assets'
        source.mkdir()
        model.config.architectures = ['Qwen3_5ForConditionalGeneration']
        model.config.save_pretrained(source)
        tokenizer.save_pretrained(source)
        (source/'generation_config.json').write_text(json.dumps({'eos_token_id':2,'pad_token_id':0}))
        assets = {p.name:p.read_bytes() for p in source.iterdir()}
        seen, entries, aliases = {}, {}, {}
        for name, tensor in model.state_dict().items():
            if 'visual' in name:
                tensor.zero_()
                continue
            if tensor.data_ptr() in seen:
                aliases[name] = seen[tensor.data_ptr()]
            else:
                seen[tensor.data_ptr()] = name
                entries[name] = {'kind':'raw','data':tensor.clone()}
        name, linear = next((n,m) for n,m in model.named_modules() if n.endswith('mlp.gate_proj'))
        centroid = make_qlinear(linear, 3, group=16).entry()
        assert torch.equal(decode_entry(centroid), unpack_entry(centroid))
        entries[name+'.weight'] = centroid
        with torch.no_grad():
            linear.weight.copy_(decode_entry(centroid))
        # Exercise the independent copied GPTQ decoder against the research one.
        scale = torch.ones(2, 8, dtype=torch.bfloat16)*.125
        weights = ((torch.arange(128).reshape(16,8)%15)-7).bfloat16()*.125
        entry = {'kind':'gptq_codes', 'code_shape':(16,8), 'bits':4,'group':8,
                 'scale':scale,'zero_value':8}
        from eaimath.pack import pack_bits
        import numpy as np
        entry['packed'] = torch.from_numpy(pack_bits(((weights.float()/.125)+8).numpy().astype(np.uint32),4))
        assert torch.equal(decode_entry(entry), unpack_gptq_entry(entry))
        from eaimath.pack import pack_tensor
        embed_name=next(n for n in entries if n.endswith('embed_tokens.weight'))
        entries[embed_name]={'kind':'selected_embeddings',
                            'selected':pack_tensor(model.get_input_embeddings().weight.detach()[:64],16)}
        predictor={'kind':'token_string_ridge_v1','vocab_size':128,'hidden_size':32,
                   'basis':pack_tensor(torch.zeros(272,32),16)}
        payload = {'format':'eaimath-centroid-residual-v1','entries':entries,'aliases':aliases,
                   'keep_ids':torch.arange(64),'embedding_predictor':predictor}
        target=int(os.environ.get('EAIMATH_WEEK5_TARGET','10'))
        if target==20:
            # Exercise the B state_dict/GPTQ/selected-row route on the same
            # native hybrid Qwen, not only a standalone tensor decoder.
            from eaimath.pack import pack_rows,unpack_tensor
            weight=linear.weight.detach().float(); outs,ins=weight.shape; group=16
            chunks=weight.reshape(outs,-1,group)
            scales=(chunks.abs().amax(-1).clamp_min(1e-6)/7).bfloat16()
            codes=(chunks/scales.float().unsqueeze(-1)).round().clamp(-7,7).reshape(outs,ins)+8
            entries[name+'.weight']={'kind':'gptq_codes','bits':4,'group':group,
                'code_shape':(ins,outs),'zero_value':8,'scale':scales.T.contiguous(),
                'packed':torch.from_numpy(pack_bits(codes.T.contiguous().numpy().astype(np.uint32),4))}
            with torch.no_grad():linear.weight.copy_(decode_entry(entries[name+'.weight']))
            rows=pack_rows(model.get_input_embeddings().weight.detach(),torch.arange(64),4,16)
            entries[embed_name]=rows
            with torch.no_grad():model.get_input_embeddings().weight[:64].copy_(unpack_tensor({**rows,'kind':'quant'}))
            payload={'format':'eaimath-r09-v1','state_dict':entries,'aliases':aliases,
                     'keep_ids':torch.arange(64),'embedding_predictor':predictor}
        write_container(payload,assets,root/'hf',target=target,candidate='native-test',effort='fast')
        package=os.environ.get('EAIMATH_WEEK5_PACKAGE')
        if package:
            package=Path(package).resolve()
            sys.path.insert(0,str(package))
            from decompression.restore import reconstruct
            # Exercise the actual exported CLI in a fresh process without the
            # research src on PYTHONPATH. Preserve only the optional native
            # Transformers test installation supplied by the caller.
            torch.save(payload,root/'learned.pt')
            env=dict(os.environ)
            env['PYTHONPATH']=os.pathsep.join(p for p in env.get('PYTHONPATH','').split(os.pathsep)
                if p and Path(p).resolve()!=Path('src').resolve())
            if target==10:
                subprocess.run([sys.executable,str(package/'compress.py'),'--model_name','unused-reference',
                    '--checkpoint_path',str(source),'--output_path',str(root/'repacked'),
                    '--pack_learned',str(root/'learned.pt'),'--prepared_source'],cwd=package,env=env,check=True)
                from eaimath.week5_container import read_container,assert_exact
                reopened,_,_=read_container(root/'repacked');assert_exact(payload,reopened)
        # Any socket access or attempt to load reference model weights fails.
        with patch('socket.socket.connect', side_effect=AssertionError('Network access forbidden')), \
             patch.object(Qwen3_5ForConditionalGeneration,'from_pretrained',side_effect=AssertionError('Reference weights forbidden')):
            report = reconstruct(root/'hf',root/'restored')
        restored = Qwen3_5ForConditionalGeneration.from_pretrained(root/'restored',local_files_only=True,dtype=torch.bfloat16).eval()
        expected = model.state_dict()
        for name,value in restored.state_dict().items():
            assert torch.equal(expected[name],value), name
        # Compare ordinary HF-loaded checkpoints on both sides. Calling .bf16()
        # on a freshly constructed test model also casts nonpersistent rotary
        # buffers; from_pretrained correctly reinitializes those in FP32.
        model.save_pretrained(root/'baseline',safe_serialization=True)
        baseline=Qwen3_5ForConditionalGeneration.from_pretrained(root/'baseline',local_files_only=True,dtype=torch.bfloat16).eval()
        ids = torch.arange(8,32).reshape(1,-1)
        with torch.no_grad():
            assert torch.equal(baseline(ids,use_cache=False).logits,restored(ids,use_cache=False).logits)
        print(json.dumps(report,indent=2))
        print('WEEK5 NATIVE OFFLINE PASS: network denied, no reference-weight loader, exact text/zero visual weights, exact logits. GPU vLLM test remains required.')


if __name__ == '__main__':
    main()
