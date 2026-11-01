#!/usr/bin/env python3
"""Tiny native Qwen gain-backward and exact standalone BF16 export; no downloads."""
import copy
import json
from pathlib import Path
import tempfile
import torch
from eaimath import frontier49 as f


def smoke():
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration, PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from safetensors import safe_open
    from eaimath.pack import pack_tensor
    from eaimath.week5_container import write_container
    training = f.script('259_train_round49')
    torch.set_num_threads(4); torch.manual_seed(4901)
    config = Qwen3_5Config(tie_word_embeddings=True, text_config=dict(vocab_size=256,
        hidden_size=128, intermediate_size=256, num_hidden_layers=32, num_attention_heads=4,
        num_key_value_heads=2, head_dim=32, linear_num_key_heads=4, linear_num_value_heads=4,
        linear_key_head_dim=32, linear_value_head_dim=32,
        layer_types=(['linear_attention']*3+['full_attention'])*8, tie_word_embeddings=True),
        vision_config=dict(depth=1, hidden_size=128, intermediate_size=256, num_heads=4,
                           out_hidden_size=128, num_position_embeddings=256))
    with tempfile.TemporaryDirectory(prefix='r49-native-') as tmp:
        root = Path(tmp); original = Qwen3_5ForConditionalGeneration(config).bfloat16().eval()
        original.save_pretrained(root/'source')
        tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({str(i): i for i in range(256)}, unk_token='0')),
            unk_token='0', bos_token='1', eos_token='2', pad_token='0')
        tok.save_pretrained(root/'source')
        # Match production from_pretrained: RoPE's nonpersistent frequencies
        # are regenerated in FP32. Calling .bfloat16() on a fresh model also
        # rounds those buffers, unlike loading a BF16 checkpoint.
        original = Qwen3_5ForConditionalGeneration.from_pretrained(
            root/'source', local_files_only=True, dtype=torch.bfloat16).eval()
        student = copy.deepcopy(original); modules = training.install(student)
        ids = torch.tensor([[1, 3, 4, 5, 2, 7, 9, 8, 6, 2]])
        pos = torch.tensor([3, 4, 5, 6, 7, 8])
        with torch.no_grad():
            expected = original(input_ids=ids, use_cache=False).logits
            assert torch.equal(student(input_ids=ids, use_cache=False).logits, expected)
        student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False}); student.train()
        logits = student(input_ids=ids, logits_to_keep=pos, use_cache=False).logits[0]
        ce, kl = training.distillation(logits, expected[0, pos], ids[0, pos+1])
        loss = kl+.1*ce; loss.backward()
        parameters = [p for p in student.parameters() if p.requires_grad]
        assert parameters and all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters)
        assert sum(float(p.grad.abs().sum()) for p in parameters) > 0
        torch.optim.SGD(parameters, lr=.1).step()
        payload = dict(entries={}, aliases={'lm_head.weight': 'model.language_model.embed_tokens.weight'})
        for key, weight in original.state_dict().items():
            if f.old.tensor_role(key) == 'excluded' or key == 'lm_head.weight':
                continue
            entry = pack_tensor(weight, bits=16)
            module = modules.get(key.removesuffix('.weight'))
            if module is not None:
                entry = dict(kind='r49_gain', base=entry, log_in=module.log_in.detach().cpu(), log_out=module.log_out.detach().cpu())
                assert torch.equal(f.decode_entry(entry), f.effective_weight(module.base, module.log_in, module.log_out))
            payload['entries'][key] = entry
        package = root/'package'; restored = root/'restored'
        write_container(payload, f.old.assets_from(root/'source'), package, target=20, candidate='gain_smoke', effort='fast')
        report = f.restore(package, restored)
        assert not report['reference_model_loaded']
        index = json.loads((restored/'model.safetensors.index.json').read_text())['weight_map']
        for key, entry in payload['entries'].items():
            with safe_open(restored/index[key], framework='pt', device='cpu') as handle:
                assert torch.equal(handle.get_tensor(key), f.decode_entry(entry)), key
        rebuilt = Qwen3_5ForConditionalGeneration.from_pretrained(restored, local_files_only=True, dtype=torch.bfloat16).eval()
        student.eval()
        for key, entry in payload['entries'].items():
            value = rebuilt.state_dict()[key]
            assert torch.equal(value, f.decode_entry(entry)), ('loaded', key, value.dtype)
        sb, rb = dict(student.named_buffers()), dict(rebuilt.named_buffers())
        for key in sb.keys() & rb.keys():
            assert torch.equal(sb[key], rb[key]), ('buffer', key)
        with torch.no_grad():
            r = rebuilt(input_ids=ids, use_cache=False).logits
            s = student(input_ids=ids, use_cache=False).logits
            assert torch.equal(r, s)
        assert rebuilt.lm_head.weight is rebuilt.model.language_model.embed_tokens.weight
    print('R49 native smoke PASS:200 channel-gain modules, checkpointed CE/KL gradients, '
          'identity parity, exact BF16 package/reload/forward and tied embeddings. '
          'Tiny CPU model, NOT full4B CUDA capacity certification.', flush=True)


if __name__ == '__main__':
    with f.script('145_smoke_round35').cpu_qwen35_kernels():
        smoke()
