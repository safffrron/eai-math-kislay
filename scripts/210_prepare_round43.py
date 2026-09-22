#!/usr/bin/env python3
"""Freeze R43 training/acceptance pools and untouched external transfer questions."""
import json
import re
from collections import Counter
from huggingface_hub import hf_hub_download
from eaimath.frontier43 import *

GSM_REV='93b5b3758d9d9841ffe81d6cd2ae2b030685b078'


def main():
    manifest=DATA/'manifest.json'
    if manifest.exists():
        report=json.loads(manifest.read_text())
        if not all(Path(p).is_file() and sha(p)==h for p,h in report['files'].items()):raise RuntimeError('Frozen R43 data changed')
        atomic_json(EVIDENCE/'data_population.json',report);print('Frozen R43 data verified');return
    audit=json.loads(Path('experiments/rounds/r42_constraint_codes/reviewed-question-audit.json').read_text())
    if sha('data/r42/audit256.jsonl')!=audit['source_sha256']:raise RuntimeError('R42 audit differs from the reviewed file')
    prep=script('161_prepare_round38');ex=prep.Exclusion();history={}
    for path in sorted(Path('data').rglob('*.jsonl')):
        # The actual R43 train/accept/validation source must be excluded even
        # when token-ID serialization makes it larger than the history cap.
        required_source=path in (Path('data/r42/natural_train.jsonl'),Path('data/r42/natural_val.jsonl'))
        if DATA in path.parents or (path.stat().st_size>100_000_000 and not required_source):continue
        for r in read_rows(path):
            q=r.get('problem') or r.get('question')
            if q:ex.add(q)
        history[str(path)]=sha(path)
    sources={};download_hashes={}
    for variant in ('main','p2'):
        path=Path(hf_hub_download('apple/GSM-Symbolic',filename=f'{variant}/test.jsonl',repo_type='dataset',revision=GSM_REV))
        sources[variant]=read_rows(path);download_hashes[variant]=sha(path)
    gsm,rejected=disjoint_gsm_selection(sources,ex)
    # Match base and extra-clause populations by original family, not by score.
    families={v:{r['family'] for r in gsm if r['variant']==v} for v in sources}
    common=set.intersection(*families.values());gsm=[r for r in gsm if r['family'] in common]
    if len(common)<8:raise RuntimeError(f'Only {len(common)} unexposed matched GSM families. Stop before training; no silent exposed-set fallback.')
    raw=read_rows('data/r42/natural_train.jsonl');random.Random(4301).shuffle(raw)
    for r in raw:
        # No numeric-only CE on obvious proof/boolean/function requests. This is
        # hygiene, not a claim the remaining source solutions are proof-checked.
        r['ce_ok']=not bool(re.search(r'prove|show that|determine whether|verify if|find all.*functions',r['problem'],re.I))
    files={'train.jsonl':raw[192:],'accept.jsonl':raw[:192],
        'validation.jsonl':read_rows('data/r42/natural_val.jsonl')[:16],
        'dev128.jsonl':read_rows('data/r42/dev128.jsonl'),
        'main.jsonl':read_rows('data/r42/main.jsonl'),
        'formal.jsonl':read_rows('data/r42/formal_holdout.jsonl'),
        'gsm.jsonl':gsm,
        'audit_diagnostic.jsonl':[{k:v for k,v in r.items() if k!='review'} for r in audit['rows'] if r['review']['status']=='no_obvious_issue']}
    for name,rows in files.items():write_rows(DATA/name,rows)
    report=dict(version=1,counts={k:len(v) for k,v in files.items()},
        training='Reused R42 natural pool only; no constraint synthetic mix; no new model-generated labels.',
        acceptance='192 disjoint optimization-probe problems; explicitly optimized, NOT held-out evidence.',
        validation='16 separate natural_val rows used only as catastrophic-collapse stop; not the transaction acceptance set.',
        gsm=dict(repo='apple/GSM-Symbolic',revision=GSM_REV,files=download_hashes,
            instances=[0,1,2,3],variants=['main','p2'],matched_original_families=len(common),rejected_template_groups=rejected,
            license='CC-BY-NC-ND-4.0; downloaded original questions, evaluation only; not redistributed or used for training.',
            warning='Fuzzy exclusion against recorded historical files <=100MB plus all actual R43 train/accept/validation source questions and their original GSM questions. Not a guarantee against unindexed history/pretraining. TA-style prompt/T1, not paper greedy/8-shot replication.'),
        audit='Post-hoc diagnostic subset only; original R42 scores unchanged; no claim remaining labels are certified.',
        historical_exclusions=history,files={str(DATA/k):sha(DATA/k) for k in files})
    atomic_json(manifest,report);atomic_json(EVIDENCE/'data_population.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('historical_exclusions','files')},indent=2))


if __name__=='__main__':main()
