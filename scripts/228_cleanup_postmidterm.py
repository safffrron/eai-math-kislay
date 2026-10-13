#!/usr/bin/env python3
"""Lean post-midterm retention. Preview by default; never touch R44 outputs.

Default: remove raw exports only when their retained exact package receipt and
both hashes verify; remove redundant packages only after payload+asset equality.
--drop-rejected also discards explicitly listed losing models and old caches.
These rejected learned weights are NOT promised byte-identically reproducible.
All data, generations, logs, metadata and submitted package paths survive.
"""
import argparse
import contextlib
import fcntl
import importlib.util
import json
from pathlib import Path
import re
import shlex
import subprocess

from eaimath.frontier44 import PARENTS, SOURCE

ROOT=Path.cwd().resolve()
spec=importlib.util.spec_from_file_location('midsem_cleanup',Path(__file__).with_name('218_cleanup_midsemester.py'))
helpers=importlib.util.module_from_spec(spec);spec.loader.exec_module(helpers)

DUPLICATES={
    'r41/packages/r39_parent':'week05-staging/a_long_kd',
    'r41/packages/a_hidden8':'r43/packages/a_hidden',
    'r41/packages/r40_ce':'r43/packages/a_parent',
    'r41/packages/week5_b':'r43/packages/b_parent',
    'r42/packages/a_parent':'r43/packages/a_parent',
    'r42/packages/a_hidden':'r43/packages/a_hidden',
    'r42/packages/b_parent':'r43/packages/b_parent',
    'r42/packages/b_tile_weight':'r43/packages/b_tile',
    'r42/packages/b_whole_weight':'r43/packages/b_whole',
    'r42/packages/x_gdn':'r41/packages/x_gdn',
}
REJECTED={
    'r34/artifacts': [n+'.ptz' for n in ('embed16','attn10','attn11','mix64_fisher','mix64_activation','mix72_fisher','mix64_fisher_a9')],
    'r35/artifacts': [n+'.ptz' for n in ('v30_e4','v24_e8','v30_e8','ar_rtn')],
    'r36/artifacts': [n+'.ptz' for n in ('x_late','x_early','x_mlp')],
    'r38/artifacts': [n+'.pt' for n in ('a_cold','a_direct','a_direct_local','a_direct_bridge1','a_direct_bridge2',
                                     'a_progressive','a_progressive_local','a_progressive_bridge1','a_progressive_bridge2')],
    'r39/artifacts': [n+'.pt' for n in ('a_short_kd','a_long_answer','a_long_residual')],
    'r40/artifacts': ['a_repeat_kd.pt','a_block_qat.pt'],
}
REJECTED_PACKAGES=[f'r42/packages/{a}_s{s}' for a in ('a_fixed','a_fixed_constraint','a_move','a_move_constraint') for s in (3072,6144)]
REJECTED_PACKAGES += [f'r43/packages/{a}_s{s}' for a in ('a_centers','a_codes_gdn','a_codes_mlp') for s in (192,768)]
REJECTED_PACKAGES += ['r43/packages/a_codes_all_s192','r42/packages/b_tile_activation']
CACHES=('r35/fields/teacher','r35/fields/student','r37/revision2/teacher-cache','r39/learning')


def inventory(root,verify=False,drop_rejected=False):
    targets={};notes=[]
    # Required next-round sources and frozen selections are never deletion targets.
    from eaimath.frontier36 import resolve_safetensor_files
    resolve_safetensor_files(root/SOURCE)
    selected=json.loads((root/'submissions/midsem/selection.json').read_text())
    for band,p in PARENTS.items():
        source=helpers.safe(root,p)
        if not source.is_file():raise ValueError('Retained finalist missing: '+str(p))
        expected=selected[{'a':'10','b':'20','c':'40'}[band]].get('sha256')
        if band=='c':expected='b87eb09f25996dd69b455ab52a00a6a494aed03d75e7905106366cacff922c68'
        if verify and helpers.sha(source)!=expected:raise ValueError('Retained finalist hash differs: '+str(p))
    def add(relative,reason,**extra):
        path=helpers.safe(root,relative)
        if path.exists(): targets[str(relative)]=dict(path=str(relative),bytes=helpers.size(path),reason=reason,**extra)
    # Preserve packages while making old raw exports unnecessary, even when the
    # package has a conservative size rejection (still a lossless research copy).
    for n in (41,42,43):
        for r in helpers.reports(root,n):
            source=Path(r.get('source',''))
            if source.suffix not in ('.pt','.ptz') or not str(source).startswith('checkpoints/'):
                continue
            raw=helpers.safe(root,source)
            package=helpers.safe(root,f'checkpoints/r{n}/packages/{r["candidate"]}/model.safetensors')
            if not raw.is_file() or not package.is_file():continue
            if not r.get('exact_roundtrip') or not r.get('source_sha256'):continue
            if package.stat().st_size!=r['physical_bytes']:raise ValueError('Retained package size mismatch')
            if verify and (helpers.sha(raw)!=r['source_sha256'] or helpers.sha(package)!=r['sha256']):
                raise ValueError('Exact raw/package receipt hash mismatch: '+str(raw))
            add(source,'raw export covered by hash-verified exact package',replacement=str(package.relative_to(root)))
    for old,new in DUPLICATES.items():
        old_file=helpers.safe(root,'checkpoints/'+old+'/model.safetensors')
        new_file=helpers.safe(root,'checkpoints/'+new+'/model.safetensors')
        if not old_file.is_file():continue
        if not new_file.is_file():raise ValueError('Duplicate replacement missing: '+str(new_file))
        if verify:
            from eaimath.week5_container import read_container,assert_exact
            left,assets,_=read_container(old_file.parent)
            right,other,_=read_container(new_file.parent)
            try:
                assert_exact(left,right)
                if assets!=other:raise ValueError('Runtime assets differ')
            except ValueError:
                notes.append('KEEP nonidentical package '+old);continue
            finally:
                del left,right,assets,other
        add(old_file.relative_to(root),'redundant package; exact decoded payload and assets verified on apply',replacement=str(new_file.relative_to(root)))
    if drop_rejected:
        for directory,names in REJECTED.items():
            for name in names:add('checkpoints/'+directory+'/'+name,'rejected/superseded model; learned bytes discarded')
        for directory in REJECTED_PACKAGES:
            add('checkpoints/'+directory+'/model.safetensors','rejected/non-shortlisted packaged model; evidence retained')
        for directory in CACHES:
            add('checkpoints/'+directory,'old capture/training cache; JSON metadata archived; exact resume lost')
    # Follow duplicate replacements to the surviving copy. A discarded losing
    # package is different from an identical package retained under another name.
    for row in targets.values():
        replacement=row.get('replacement');seen=set()
        while replacement in targets and replacement not in seen:
            seen.add(replacement);replacement=targets[replacement].get('replacement')
        if row.get('replacement') in targets and not replacement:
            row['reason']='rejected model and its redundant raw export; evidence retained, learned bytes discarded'
            row.pop('replacement',None)
        elif replacement:
            if replacement in seen:raise ValueError('Cyclic retention replacements')
            row['replacement']=replacement
    if any(str(p) in targets for p in PARENTS.values()):raise ValueError('Finalist selected for deletion')
    return sorted(targets.values(),key=lambda r:r['path']),notes


def active():
    lines=subprocess.check_output(['ps','-eo','args'],text=True).splitlines()
    for line in lines:
        try:words=shlex.split(line)
        except ValueError:continue
        names=[Path(w).name for w in words if w.endswith(('.py','.sh')) and '\n' not in w]
        if any(re.search(r'(?:round|frontier)(?:3[4-9]|4[0-4])',n) for n in names):return True
    return bool(helpers.active_workers())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--apply',action='store_true');p.add_argument('--drop-rejected',action='store_true');a=p.parse_args()
    if not (ROOT/'pyproject.toml').is_file() or not (ROOT/'.git').exists():raise SystemExit('Run in research repo')
    if active():raise SystemExit('Research/evaluation worker active; stop/wait before cleanup')
    with contextlib.ExitStack() as stack:
        for n in range(34,45):
            lock=ROOT/f'.work/r{n}/runner.lock';lock.parent.mkdir(parents=True,exist_ok=True)
            handle=stack.enter_context(lock.open('a'))
            try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise SystemExit(f'R{n} active; no cleanup')
        rows,notes=inventory(ROOT,verify=a.apply,drop_rejected=a.drop_rejected)
        for note in notes:print(note)
        for row in rows:print(f'{row["bytes"]/2**30:7.2f} GiB  {row["path"]} — {row["reason"]}')
        print(f'Total candidate logical size {sum(r["bytes"] for r in rows)/2**30:.2f} GiB; duplicate equality checked on apply; not a guaranteed du reduction.')
        print('KEEP R14 source; Week08 A/B/C; historical submission packages; distinct R41/R43 shortlist; all data and experiment evidence.')
        if a.apply and rows:
            helpers.apply(ROOT,rows,
                retention='R44 parents/source, published packages, distinct shortlist, all data and experiment evidence retained',
                recovery_note='Not sent to trash. Rows with a replacement retain equivalent model payloads; rejected weights without a replacement are discarded. Old training resume needs recomputation, not guaranteed byte-identical.')
        elif not a.apply:print('DRY RUN. Repeat with --apply only after accepting the printed scope.')


if __name__=='__main__':main()
