#!/usr/bin/env python3
"""Archive supplied R43 results and independently reconcile counts/paired evidence.

Never rescoring or relabeling responses. No GPU, upload or new experiment.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path('experiments/rounds/r43_accepted_discrete')
SUFFIXES = ('_main', '_formal', '_gsm_s4320', '_gsm_s4330', '_audit_diagnostic')


def exact_p(lost, won):
    n = lost + won
    return min(1., 2 * sum(math.comb(n, i) for i in range(min(lost, won) + 1)) / 2**n)


def review(e, f):
    runs = {k: v for k, v in e.items() if isinstance(v, dict) and 'accuracy' in v}
    assert set(runs) == set(f)
    paired = {}
    for name, r in runs.items():
        assert math.isclose(r['accuracy'], r['correct'] / r['n'])
        assert sum(r['wrong_taxonomy'].values()) == r['n'] - r['correct']
        assert r['wrong_taxonomy'] == f[name]['taxonomy']
        suffix = next((s for s in SUFFIXES if name.endswith(s)), None)
        for ref, p in r.get('paired', {}).items():
            lost, won = p['lost_ids'], p['won_ids']
            assert len(set(lost)) == len(lost) and len(set(won)) == len(won)
            assert not set(lost) & set(won)
            assert len(won) - len(lost) == p['net'] == r['correct'] - runs[ref + suffix]['correct']
            paired[name + '_vs_' + ref] = dict(lost=len(lost), won=len(won), net=p['net'],
                delta=p['net']/r['n'], mcnemar_exact_two_sided=exact_p(len(lost), len(won)))
            paired[name + '_vs_' + ref]['dataset_nets'] = {
                dataset: sum(i.startswith(dataset+':') for i in won)-sum(i.startswith(dataset+':') for i in lost)
                for dataset in sorted({i.split(':')[0] for i in lost+won})}
    unique = {k: v for k, v in runs.items() if not v.get('reused_from')}
    assert sum(r['n'] for r in unique.values()) == e['total_responses']
    assert round(sum(r['n']*r['mean_tokens'] for r in unique.values())) == e['total_generated_tokens']
    assert len([k for k in runs if k.endswith('_main')]) == 11
    for name in [k.removesuffix('_main') for k in runs if k.endswith('_main')]:
        assert all(name+s in runs for s in SUFFIXES)
    train = {}
    for key, r in e.items():
        if not key.startswith('train_'):
            continue
        h = r['history']
        assert [v['step'] for v in h] == list(range(1, r['step'] + 1))
        accepted = [v for v in h if v.get('accepted') or v.get('commit')]
        assert len(accepted) == r['accepted']
        val = [dict(step=v['step'], **v['validation']) for v in h if 'validation' in v]
        # Validate each actual committed transaction against the declared rule.
        for v in accepted:
            after = v['commit']['after'] if 'commit' in v else next(a['after'] for a in v['attempts'] if a['accepted'])
            before = v['before']
            assert len(before) == len(after) == 4
            assert sum(after) < sum(before) - 1e-6 * len(before)
            assert all(b <= a + max(1e-5, .01*abs(a)) for a, b in zip(before, after))
        t = dict(step=r['step'], accepted=len(accepted), acceptance_rate=len(accepted)/len(h),
                 stopped=r['stopped'], elapsed_hours=r.get('elapsed_hours'), validation=val,
                 validation_relative_change=val[-1]['current']/val[-1]['initial']-1,
                 optimized_probe_ids=len({i for v in h for i in v['probe_ids']}))
        if 'final_low' in r:
            old, new = set(r['original_low']), set(r['final_low'])
            assert len(old) == len(new) == 36
            assert r['rewound'] == 0
            t.update(precision_exchanges=len(accepted), final_upgrades=sorted(old-new),
                     final_downgrades=sorted(new-old), net_changed_matrices=len(old^new),
                     physical_measurements=r['physical_measurements'])
        else:
            t.update(cumulative_changes=sum(a['changes'] for v in h for a in v['attempts'] if a['accepted']),
                     unique_changed_matrices=len({v['name'] for v in accepted}))
        train[key] = t
    packages = {k: v for k, v in e.items() if k.startswith('package_')}
    for p in packages.values():
        assert p['exact_roundtrip'] and p['status'] == 'SIZE_PASS'
        assert p['margin_bytes'] == p['conservative_ceiling']-p['physical_bytes'] > 0
        restore = e['restore_' + p['candidate'] + '.json']
        assert restore['compressed_sha256'] == p['sha256']
    return dict(status='GENERATION_EVIDENCE_COMPLETE_REVIEWED', reported_runs=len(runs),
        executed_generation_runs=len(unique), response_rows=e['total_responses'],
        generated_tokens=e['total_generated_tokens'], physical_packages=len(packages),
        training=train, paired=paired, family_intervals=e['gsm_family_clusters'],
        completion_caveat='All planned surviving candidate panels and collector output supplied. No final runner progress/cleanup marker or wall time was attached.',
        limitations=['No independent rescore without complete generations.',
            'Failure excerpts are stratified examples, not a prevalence sample.',
            'GSM 800 responses per model share 400 questions in 50 original families.',
            'Family intervals are supplied collector results; full GSM family mapping/generations not attached for independent reconstruction.',
            'Exploratory comparisons, no multiplicity adjustment; single training seed.',
            'Main/formal are exposed; DeepMath179 is explicitly post-hoc, not a fresh holdout.',
            'No official eval.sh certification, upload or midsemester submission.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('failures', type=Path)
    parser.add_argument('final_text', type=Path)
    args = parser.parse_args()
    e = json.loads(args.evidence.read_text()); f = json.loads(args.failures.read_text())
    report = review(e, f)
    report['sources'] = {label: dict(bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                        for label, p in vars(args).items()}
    # Preserve selected diagnostic examples, not the whole 11MB duplicated panel.
    wanted = {
        'a_hidden_formal': ['constraint42:09010f34dc332623508c', 'constraint42:beaeeb63a5d6eb07101f'],
        'a_hidden_gsm_s4320': ['gsm43:p2:24:1', 'gsm43:p2:1:3', 'gsm43:p2:47:1'],
        'a_centers_main': ['math500:282', 'math500:213', 'aime25:28'],
        'a_codes_mlp_formal': ['constraint42:02aab05b48b5ca5f9a94'],
        'a_codes_gdn_formal': ['constraint42:c013fe40d152a81ac053', 'constraint42:9233bdd77297283b94fa'],
        'b_tile_main': ['aime25:22', 'aime25:1', 'hmmt_feb25:16'],
        'b_exchange_kl_main': ['math500:491', 'aime25:13'],
        'b_exchange_kl_gsm_s4320': ['gsm43:p2:46:3', 'gsm43:p2:33:0', 'gsm43:main:7:1'],
        'bf16_gsm_s4320': ['gsm43:p2:33:1', 'gsm43:p2:45:1', 'gsm43:p2:12:2'],
    }
    excerpts = {}
    for name, ids in wanted.items():
        pool = f[name]['examples'] + f[name].get('paired_examples', [])
        excerpts[name] = [r for r in pool if r['example_id'] in ids]
        assert set(ids) <= {r['example_id'] for r in excerpts[name]}
    for name, data in [('reviewed-evidence.json', e), ('reviewed-response-metrics.json', report),
                       ('reviewed-failure-excerpts.json', excerpts)]:
        (ROOT/name).write_text(json.dumps(data, indent=2)+'\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('training', 'paired', 'family_intervals')}, indent=2))


if __name__ == '__main__':
    main()
