#!/usr/bin/env python3
"""Export a self-contained Week05 code folder; no model weights or uploads."""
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
                elif module=='eaimath':
                    pending.extend(a.name for a in node.names if (REPO/'src/eaimath'/f'{a.name}.py').is_file())
            elif isinstance(node,ast.Import):
                pending.extend(a.name.split('.')[1] for a in node.names if a.name.startswith('eaimath.'))
    return found


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True,help='New empty Submission01 directory')
    p.add_argument('--target',type=int,choices=(10,20),default=10)
    args=p.parse_args();out=args.output
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    shutil.copytree(REPO/'submissions/week05_compression10',out,dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    if args.target == 20:
        shutil.copytree(REPO/'submissions/week05_compression20',out,dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        project=out/'pyproject.toml'
        project.write_text(project.read_text().replace('compression10','compression20')
                           .replace('learned-codebook reconstruction','budgeted mixed-bit reconstruction'))
    vendor=out/'compression/vendor/eaimath';vendor.mkdir(parents=True)
    (vendor.parent/'__init__.py').write_text('"""Frozen local numerical/training dependencies."""\n')
    training_names=TRAINING if args.target==10 else ('09_brevity_sft','07_make_checkpoint','10_build_gptq','14_pack_submission','140_build_round35')
    initial=['__init__','frontier38','frontier39','frontier35','artifact','pack',
             'embedding_predictor','model','data','answers','peft_compat','week5_container']
    if args.target==20:initial += ['week5_budget','week5_restore']
    for name in training_names:
        for node in ast.walk(ast.parse((REPO/'scripts'/f'{name}.py').read_text())):
            if isinstance(node,ast.ImportFrom) and (node.module or '').startswith('eaimath.'):
                initial.append(node.module.split('.')[1])
            elif isinstance(node,ast.ImportFrom) and node.module=='eaimath':
                initial.extend(a.name for a in node.names if (REPO/'src/eaimath'/f'{a.name}.py').is_file())
    modules=dependencies(initial)
    for name in sorted(modules):shutil.copy2(REPO/'src/eaimath'/f'{name}.py',vendor/f'{name}.py')
    training=out/'compression/training';training.mkdir()
    for name in training_names:shutil.copy2(REPO/'scripts'/f'{name}.py',training/f'{name}.py')
    if args.target==20:
        r35=training/'140_build_round35.py'
        source=r35.read_text().replace('Path("data/r35/gold.jsonl").read_text()', 'CALIBRATION.read_text()')
        source=source.replace('def source_weight(', 'CALIBRATION = Path("data/r35/gold.jsonl")\n\n\ndef source_weight(')
        r35.write_text(source)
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
    sha,size,ceiling=(('d47a75531e1bfac0482606e705a3e7366c1e3494fa76b25c0cfcd391843f4338',847371973,864000000)
                      if args.target==10 else ('c188ad0e9ab98647539ad2dfdea28dacf3830d3e2cfbfd4aab379ab8317d3fce',1709568267,1728000000))
    (out/'source-manifest.json').write_text(json.dumps(dict(files=files,
        expected_checkpoint_sha256=sha, expected_checkpoint_bytes=size, ceiling_bytes=ceiling,
        status='Code exported; official eval.sh verification must be recorded separately'),indent=2)+'\n')
    print(out.resolve())


if __name__=='__main__':main()
