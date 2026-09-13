#!/usr/bin/env python3
"""Export the self-contained 10% code folder; no model weights or uploads."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil

REPO=Path(__file__).resolve().parents[1]
TRAINING=('09_brevity_sft','162_learn_round38_a','170_train_round39_a')


def dependencies(initial):
    pending=list(initial); found=set()
    while pending:
        name=pending.pop()
        if name in found:continue
        path=REPO/'src/eaimath'/f'{name}.py'
        if not path.is_file():raise FileNotFoundError(path)
        found.add(name)
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node,ast.ImportFrom):
                module=node.module or ''
                if node.level==1 and module:pending.append(module.split('.')[0])
                elif module.startswith('eaimath.'):pending.append(module.split('.')[1])
            elif isinstance(node,ast.Import):
                pending.extend(a.name.split('.')[1] for a in node.names if a.name.startswith('eaimath.'))
    return found


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True,help='New empty Submission01 directory')
    args=p.parse_args();out=args.output
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    shutil.copytree(REPO/'submissions/week05_compression10',out,dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    vendor=out/'compression/vendor/eaimath';vendor.mkdir(parents=True)
    (vendor.parent/'__init__.py').write_text('"""Frozen local numerical/training dependencies."""\n')
    modules=dependencies(['__init__','frontier38','frontier39','frontier35','artifact','pack',
                          'embedding_predictor','model','data','answers','peft_compat','week5_container'])
    for name in sorted(modules):shutil.copy2(REPO/'src/eaimath'/f'{name}.py',vendor/f'{name}.py')
    training=out/'compression/training';training.mkdir()
    for name in TRAINING:shutil.copy2(REPO/'scripts'/f'{name}.py',training/f'{name}.py')
    source=(REPO/'src/eaimath/week5_restore.py').read_text()
    for name in ('week5_container','pack','embedding_predictor'):
        source=source.replace(f'from .{name} import ',f'from compression.vendor.eaimath.{name} import ')
    (out/'decompression/restore.py').write_text(source)
    prep=(REPO/'scripts/183_prepare_week5_candidates.py').read_text()
    tree=ast.parse(prep)
    nodes=[n for n in tree.body if (isinstance(n,ast.FunctionDef) and n.name=='runtime_assets') or
           (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='ASSETS' for t in n.targets))]
    (out/'compression/assets.py').write_text('import json\n\n'+'\n\n'.join(ast.get_source_segment(prep,n) for n in nodes)+'\n')
    files={str(f.relative_to(out)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(out.rglob('*')) if f.is_file()}
    (out/'source-manifest.json').write_text(json.dumps(dict(files=files,
        expected_checkpoint_sha256='d47a75531e1bfac0482606e705a3e7366c1e3494fa76b25c0cfcd391843f4338',
        expected_checkpoint_bytes=847371973, ceiling_bytes=864000000,
        status='Code staged; Pandu offline restore passed; TA0.22 serving and HF upload pending'),indent=2)+'\n')
    print(out.resolve())


if __name__=='__main__':main()
