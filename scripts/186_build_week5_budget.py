#!/usr/bin/env python3
"""CPU-only R40 extension: physically budgeted B hybrids and a Week2 control.

Never overwrites the running R40's models, state, training or evaluation policy.
No upload; no use of the reserved x_gdn/R34 candidate. Reuse exact fitted grids.
"""
import importlib.util
import json
from pathlib import Path

import torch
from eaimath.artifact import load_artifact
from eaimath.week5_budget import POLICIES, measure_options, select, hybrid
from eaimath.week5_container import read_container, write_container, file_sha

ROOT = Path('checkpoints/week05-budget')
EVIDENCE = Path('experiments/weekly/week05/runtime/budget')
R13 = Path('checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz')


def save_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(report, indent=2)+'\n'); tmp.replace(path)


def main():
    torch.set_num_threads(8)
    source = Path('checkpoints/week05-staging/b_ar200')
    high, assets, manifest = read_container(source)
    if manifest['candidate'] != 'b_ar200':
        raise ValueError('Expected staged AutoRound200, not a reserved reference')
    low = load_artifact(R13)
    if file_sha(R13) != '2b63ba3af765f54baf78536c0b46b4a8ccf9f6ac2b294001b7653e9069410091':
        raise ValueError('R13 source changed')
    spec = importlib.util.spec_from_file_location('prepare', Path(__file__).with_name('183_prepare_week5_candidates.py'))
    prep = importlib.util.module_from_spec(spec); spec.loader.exec_module(prep)
    low = prep.deploy_payload(low, 'r13_control')
    contract = dict(version=1, source_sha256=file_sha(source/'model.safetensors'),
                    low_sha256=file_sha(R13), planned_physical_bytes=1_710_000_000,
                    policies=list(POLICIES))
    cp = EVIDENCE/'contract.json'
    if cp.exists() and json.loads(cp.read_text()) != contract:
        raise ValueError('Budget experiment inputs changed; leave existing results intact')
    save_report(cp, contract)
    proxy = EVIDENCE/'substitution-options.json'
    if proxy.exists():
        options = json.loads(proxy.read_text())
    else:
        options = measure_options(high['state_dict'], low['state_dict'])
        save_report(proxy, options)
    required = (source/'model.safetensors').stat().st_size-contract['planned_physical_bytes']
    reports, identities = {}, {}
    for policy in POLICIES:
        name = 'b_budget_'+policy
        names = select(options, required, policy)
        identity = tuple(sorted(names))
        if identity in identities:
            reports[name] = dict(status='DUPLICATE', same_as=identities[identity], selected=names)
            continue
        identities[identity] = name
        path, report_path = ROOT/name, EVIDENCE/(name+'.json')
        if report_path.exists():
            report = json.loads(report_path.read_text())
            if report['selected'] != names or file_sha(path/'model.safetensors') != report['sha256']:
                raise ValueError(f'Completed candidate changed: {name}')
        else:
            report = write_container(hybrid(high, low, names), assets, path, target=20, candidate=name)
            report.update(selected=names, selection=policy,
                          predicted_saving=sum(r['saving'] for r in options if r['name'] in names),
                          changed='selected MLP4 AutoRound -> calibrated MLP3 R13',
                          protected='all GDN, full-attention, embeddings, predictor and token IDs from AutoRound')
            save_report(report_path, report)
        reports[name] = report
        print(json.dumps(report, indent=2), flush=True)
    # This is a comparison-only base, NOT a new submission. Runner applies the
    # exact frozen R18 adapter to reproduce Week2, using a full-vocab restore.
    name = 'week2_base_control'
    rp = EVIDENCE/(name+'.json')
    if rp.exists():
        report = json.loads(rp.read_text())
        if file_sha(ROOT/name/'model.safetensors') != report['sha256']:
            raise ValueError('Week2 comparison base changed')
    else:
        report = write_container(low, assets, ROOT/name, target=20, candidate=name)
        save_report(rp, report)
    reports[name] = report
    save_report(EVIDENCE/'builds.json', reports)
    print('BUDGET BUILD COMPLETE. Size is measured, accuracy is untested. No uploads.', flush=True)


if __name__ == '__main__':
    main()
