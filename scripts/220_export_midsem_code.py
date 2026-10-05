#!/usr/bin/env python3
"""Export a standalone Midsem submission; never alter previous-week folders."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ('09_brevity_sft', '07_make_checkpoint', '10_build_gptq', '14_pack_submission',
            '140_build_round35', '162_learn_round38_a', '170_train_round39_a',
            '178_train_round40_a', '195_train_round41', '188_eval_week5_budget',
            '30_capture_sensitivity', '33_build_block_adaptive_c', '36_pack_block_adaptive_c',
            '51_capture_fisher_sensitivity')


def export(target, out):
    if out.exists() and any(out.iterdir()): raise FileExistsError(out)
    selection = json.loads((ROOT/'submissions/midsem/selection.json').read_text())[str(target)]
    out.mkdir(parents=True, exist_ok=True)
    for name in ('compress.py', 'compression'):
        source = ROOT/'submissions/midsem'/name
        if source.is_dir(): shutil.copytree(source, out/name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        else: shutil.copy2(source, out/name)
    shutil.copy2(ROOT/'submissions/week05_compression10/decompress.py', out/'decompress.py')
    (out/'decompression').mkdir()
    (out/'decompression/__init__.py').write_text('"""Offline BF16 reconstruction."""\n')
    vendor = out/'compression/vendor/eaimath'; vendor.mkdir(parents=True)
    (vendor.parent/'__init__.py').write_text('')
    for source in (ROOT/'src/eaimath').glob('*.py'): shutil.copy2(source, vendor/source.name)
    # Dynamic helpers must resolve inside this export, not the TA working dir.
    helper = vendor/'frontier39.py'
    helper.write_text(helper.read_text().replace("Path('scripts')", "Path(__file__).resolve().parents[2] / 'training'"))
    training = out/'compression/training'; training.mkdir()
    for name in TRAINING: shutil.copy2(ROOT/'scripts'/f'{name}.py', training/f'{name}.py')
    rounding = training/'140_build_round35.py'
    rounding.write_text(rounding.read_text().replace('Path("data/r35/gold.jsonl").read_text()', 'CALIBRATION.read_text()')
                        .replace('def source_weight(', 'CALIBRATION = None\n\n\ndef source_weight('))
    shutil.copy2(ROOT/'submissions/week05_compression20/compression/pipeline.py', out/'compression/legacy_b.py')
    source = (ROOT/'src/eaimath/week5_restore.py').read_text()
    for name in ('week5_container', 'pack', 'embedding_predictor'):
        source = source.replace(f'from .{name} import ', f'from compression.vendor.eaimath.{name} import ')
    (out/'decompression/restore.py').write_text(source)
    prep = (ROOT/'scripts/183_prepare_week5_candidates.py').read_text()
    nodes = [n for n in ast.parse(prep).body if (isinstance(n, ast.FunctionDef) and n.name == 'runtime_assets') or
             (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'ASSETS' for t in n.targets))]
    (out/'compression/assets.py').write_text('import json\n\n'+'\n\n'.join(ast.get_source_segment(prep,n) for n in nodes)+'\n')
    evidence = json.loads((ROOT/'experiments/rounds/r42_constraint_codes/reviewed-evidence.json').read_text())
    (out/'compression/b-selection.json').write_text(json.dumps(evidence['package_b_tile_weight.json']['selected'], indent=2)+'\n')
    (out/'selection.json').write_text(json.dumps(dict(target=target, **selection), indent=2)+'\n')
    pyproject = (ROOT/'submissions/week05_compression10/pyproject.toml').read_text()
    pyproject = pyproject.replace('week05-compression10', f'week08-compression{target}')
    pyproject = pyproject.replace('Offline Qwen3.5 learned-codebook reconstruction', 'Offline Qwen3.5 compressed-model reconstruction')
    pyproject = pyproject.replace('[tool.uv]', 'quant = ["gptqmodel==7.3.2", "auto-round==0.14.2", "ninja>=1.11"]\n\n[tool.uv]')
    (out/'pyproject.toml').write_text(pyproject)
    (out/'README.md').write_text(readme(target, selection))
    files = {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(out.rglob('*')) if p.is_file()}
    (out/'source-manifest.json').write_text(json.dumps(dict(files=files,
        status='PREPARED_NOT_OFFICIALLY_VERIFIED', candidate=selection['candidate']), indent=2)+'\n')
    return out


def readme(target, selection):
    identity = ('This is the exact previously submitted Week02 R18 nested-tail model in a new offline container.\n'
                'The preparation verifies the original SHA256 and exact decoded BF16 text-weight equivalence;\n'
                'there is no new training or calibration for the submitted file. Official Week08 verification is still required.\n'
                if target == 40 else '')
    dtype = {10: 'learned ternary MLP/GDN indices and eight-level attention indices with BF16 group centroids',
             20: 'packed GPTQ W3/W4 codes, protected higher-precision tensors and group scales',
             40: 'row-block mixed-width integer codes, FP16 group scales and BF16 protected tensors'}[target]
    return f'''# 25M2111 — Week08 (Midsem) — Compression {target}%

## Status and model

Candidate: `{selection['candidate']}`. Prepared for verification, not yet certified by official eval.sh.
Do not mark the form verified until a successful receipt for these exact URLs exists.
Per the TA's 5 October clarification, verify with week 8 and submit these same Week08 URLs.
The official eval.sh is not patched. The verifier records the compatible cu129 dependency source.
Previous-week submissions are unchanged.
{identity}

Base dtype: **torch.bfloat16**. Compressed representation: **{dtype}**,
stored losslessly in a self-contained uint8 safetensors container.
Decompressed dtype: **torch.bfloat16** (TA clarification).

## Setup and offline decompression

Use Python 3.12. Install dependencies on an internet-connected machine before moving to the offline compute node:

```bash
uv sync
hf download safffrron/25M2111-Week08-Compression{target}-Submission01 --local-dir /absolute/path/compressed
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --no-sync python decompress.py \\
  --model_name Qwen/Qwen3.5-4B \\
  --checkpoint_path /absolute/path/compressed \\
  --output_path /absolute/path/restored
```

The output directory must be empty. Decompression uses only the downloaded checkpoint;
it does not download reference weights, require calibration data, use CUDA, or request credentials.
`model_name` is informational. The result is a standard multimodal Qwen3.5 BF16 HF checkpoint;
unused vision tensors are zero, and text inference uses the full vocabulary.
No custom logits processor, output mask, prompt override or answer lookup is used.

Evaluate the restored directory with the current course evaluator: temperature 1,
32,000 output tokens per question, thinking enabled, BF16. The official grader controls inference.
This repository does not override its sampler. Prospective compressed CUDA execution is not
implemented; the standard evaluation path expands to BF16 and makes no measured speedup claim.

## Reproduce compression (not required for evaluation)

The default command executes the selected training/quantization recipe from a local BF16 base:

```bash
CUDA_VISIBLE_DEVICES=0 python compress.py \\
  --model_name Qwen/Qwen3.5-4B \\
  --checkpoint_path /absolute/path/base-qwen \\
  --output_path /absolute/path/new-compressed \\
  --calibration_dir /absolute/path/calibration \\
  --work_dir /absolute/path/empty-training-work
```

The reconstruction environment above is sufficient for decompress.py. Training additionally
uses the project's verified stack: torch2.10.0, transformers5.14.1, peft0.18.0,
accelerate1.14.0, datasets5.0.1, math-verify0.9.0. For target20, also use GPTQModel7.3.2
and AutoRound0.14.2 (the vendored code verifies the measured AutoRound version).
Do not upgrade the existing research environment for an evaluation-only run.
Use one visible GPU (`--device cuda:0`); a full retraining run is not a smoke test.

Supply the original train-only calibration inputs separately; they are not HF model files:
- All targets: `traces.jsonl` for short2500 SFT. Target40 also uses it for activation capture.
- Target20: `r35/gold.jsonl` (verified training trajectories).
- Target10: `shared.pt` with frozen `keep_ids` and `embedding_predictor`,
  `r38/a_train512.jsonl`, `r38/a_val64.jsonl`, `r38/manifest.json`, and
  `r39/`, `r40/`, `r41/`, each with `a_train.jsonl`, `a_val.jsonl`, `manifest.json`.
  These are the recorded compression-training corpora/state, not evaluation answers.

Use `--prepared_source` only if checkpoint_path is already the short2500 BF16 source;
otherwise the pipeline performs that SFT stage itself. Run training from an empty work directory.
Numerical/kernel differences can change retraining results; exact published model hashes are
recorded separately from recipe reproduction. Full retraining has not been rerun for this export.

For explicit packaging-only use, pass `--learned_artifact /absolute/path/learned.pt`
(or a previously packed container directory). This re-encodes existing learned values and does
**not** claim to reproduce training. The decoder is entirely independent of training inputs.

HF must contain only `model.safetensors` plus HF-managed `.gitattributes`; no README,
source code, training data, logs, reports or evaluation outputs belong there.
Keep both repositories immutable after form submission and grant TAs GitHub collaborator access.
'''


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('target', type=int, choices=(10,20,40))
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); print(export(a.target, a.output).resolve())
