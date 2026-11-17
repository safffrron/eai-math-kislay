#!/usr/bin/env python3
"""Review owner-supplied R51 JSON without extracting archives or changing runs."""
import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import random
import statistics as st
import tarfile


PANELS = {'hmmt_dev': 63, 'hmmt_nov': 30, 'transfer': 128}
SEEDS = (5101, 5102, 5103)
CASES = {
    'a_parent_hmmt_dev_s5101': ['MathArena/hmmt_feb_2026:8', 'MathArena/hmmt_feb_2025:1'],
    'b_parent_hmmt_dev_s5101': ['MathArena/hmmt_feb_2026:17', 'MathArena/hmmt_feb_2026:10'],
    'b_dense30k_s384_hmmt_dev_s5101': ['MathArena/hmmt_feb_2026:17', 'MathArena/hmmt_feb_2025:10', 'MathArena/hmmt_feb_2026:22'],
    'b_aqlm_hmmt_dev_s5101': ['MathArena/hmmt_feb_2025:1'],
    'b_sparse30k_s32_hmmt_nov_s5101': ['MathArena/hmmt_nov_2025:26'],
    'source4b_hmmt_dev_s5101': ['MathArena/hmmt_feb_2026:10', 'MathArena/hmmt_feb_2026:31'],
}


def read_archive(path):
    result = {}
    prefix = 'experiments/rounds/r51_dense_contest/runtime/'
    with tarfile.open(path, 'r:gz') as archive:
        total = 0
        for member in archive:
            p = PurePosixPath(member.name)
            if (not member.isfile() or p.is_absolute() or '..' in p.parts
                    or not member.name.startswith(prefix) or p.suffix != '.json'
                    or member.name in result):
                raise ValueError('Unexpected archive member: ' + member.name)
            total += member.size
            if member.size > 32_000_000 or total > 100_000_000:
                raise ValueError('Unexpected archive size')
            result[member.name] = json.load(archive.extractfile(member))
    return result


def paired_interval(a, b):
    if a.keys() != b.keys():
        raise ValueError('Question identity mismatch')
    differences = [b[k] - a[k] for k in sorted(a)]
    rng = random.Random(5101)
    draws = sorted(st.mean(rng.choices(differences, k=len(differences))) for _ in range(10000))
    return dict(delta=st.mean(differences), question_cluster_bootstrap_95=[draws[249], draws[9749]],
                better_questions=sum(x > 0 for x in differences),
                worse_questions=sum(x < 0 for x in differences), unique_questions=len(a),
                caveat='Descriptive paired interval; dev selected nominees; not multiplicity-adjusted.')


def derive(evidence, failures, archive):
    candidates = evidence['candidates']
    if evidence['status'] != 'COMPLETE' or len(candidates) != 69:
        raise ValueError('Expected completed R51 evidence')
    base = 'experiments/rounds/r51_dense_contest/runtime/'
    if archive[base+'evidence.json'] != evidence or archive[base+'failure-examples.json'] != failures:
        raise ValueError('Standalone files differ from archive')
    panels = {}; sizes = {}; training = {}; calibration = {}; confirmations = {}
    for name, c in candidates.items():
        build = c['build']
        if build:
            if build['candidate'] != name or not build['exact_roundtrip'] or build['status'] != 'SIZE_PASS':
                raise ValueError('Unexpected build identity/roundtrip/status: '+name)
            margin = build['conservative_ceiling'] - build['charged_directory_bytes']
            if margin < 0:raise ValueError('Oversize build: '+name)
            sizes[name] = dict(charged_bytes=build['charged_directory_bytes'], margin_bytes=margin)
            if archive[base+'build_'+name+'.json'] != build:
                raise ValueError('Build receipt mismatch: '+name)
        for key, s in c['panels'].items():
            panel, seed = key.rsplit('_s', 1); fk = name+'_'+key; f = failures[fk]
            if (s['n'] != PANELS[panel] or s['expected_n'] != s['n']
                    or not 0 <= s['correct'] <= s['n']
                    or not math.isclose(s['accuracy'], s['correct']/s['n'])
                    or f['wrong'] != s['n']-s['correct']
                    or f['truncated']+f['finished_wrong'] != f['wrong']
                    or f['truncated'] > round(s['truncation']*s['n'])
                    or f['unparsed'] != s['n']-round(s['parse']*s['n'])
                    or len(f['examples']) != min(10, f['wrong'])
                    or any(r['correct'] for r in f['examples'])):
                raise ValueError('Panel/failure mismatch: '+fk)
            if archive[base+fk+'/summary.json'] != s or archive[base+fk+'/contract.json'] != s['contract']:
                raise ValueError('Archive panel differs: '+fk)
            for r in f['examples']:
                if r['tokens'] > 32000 or (not r['finished'] and r['tokens'] != 32000):
                    raise ValueError('Unexpected token boundary: '+fk)
            panels[fk] = dict(n=s['n'], correct=s['correct'], wrong=f['wrong'],
                wrong_truncated=f['truncated'], wrong_finished=f['finished_wrong'],
                unparsed=f['unparsed'], mean_tokens=s['mean_tokens'])
        if 'hmmt_question_means' in c:
            means = c['hmmt_question_means']; dev = [c['panels']['hmmt_dev_s'+str(s)] for s in SEEDS]
            if len(means) != 63 or not math.isclose(sum(means.values())*3, sum(s['correct'] for s in dev)):
                raise ValueError('Seed/question mean mismatch: '+name)
            confirmations[name] = dict(hmmt_dev_correct=sum(s['correct'] for s in dev), draws=189,
                unique_questions=63, mean_single_attempt=st.mean(means.values()),
                nov_correct=c['panels']['hmmt_nov_s5101']['correct'],
                transfer_correct=c['panels']['transfer_s5101']['correct'],
                dev_wrong_truncated=sum(failures[name+'_hmmt_dev_s'+str(s)]['truncated'] for s in SEEDS),
                dev_wrong_finished=sum(failures[name+'_hmmt_dev_s'+str(s)]['finished_wrong'] for s in SEEDS))
            if name not in ('a_parent', 'b_parent'):
                confirmations[name]['paired_dev'] = paired_interval(
                    candidates[name[0]+'_parent']['hmmt_question_means'], means)
    if set(panels) != set(failures):raise ValueError('Unexpected failure panels')
    for key, flip in evidence['paired_flips'].items():
        seed = key.rsplit('_s', 1)[1]
        # Candidate names contain underscores; identify the panel suffix explicitly.
        suffix = next(p+'_s'+seed for p in PANELS if key.endswith(p+'_s'+seed))
        name = key[:-(len(suffix)+1)]
        a = candidates[flip['parent']]['panels'][suffix]; b = candidates[name]['panels'][suffix]
        if (flip['n'] != a['n'] or flip['parent_only']-flip['new_only'] != a['correct']-b['correct']
                or not 0 <= flip['parent_only'] <= a['correct']
                or not 0 <= flip['new_only'] <= b['correct']):
            raise ValueError('Paired flip mismatch: '+key)
    for path, d in archive.items():
        filename = path.rsplit('/', 1)[-1]
        if not filename.startswith('train_'):continue
        name = filename[6:-5]; h = d['history']; v = d['validation_history']
        if [r['step'] for r in h] != list(range(1, len(h)+1)):
            raise ValueError('Noncontiguous training history: '+name)
        if any(not math.isfinite(r[k]) for r in h for k in ('ce','grad_norm','parent_kl','lr')):
            raise ValueError('Nonfinite training statistic: '+name)
        if sum(r['direct_labels'] for r in h) != d['direct_labels'] or sum(r['prefix_tokens'] for r in h) != d['prefix_tokens']:
            raise ValueError('Training exposure mismatch: '+name)
        last = candidates[f'{name}_s{len(h)}']['build']['training']
        if last['history'] != h or last['validation_history'] != v:
            raise ValueError('Export/training history mismatch: '+name)
        training[name] = dict(steps=len(h), direct_labels=d['direct_labels'], prefix_tokens=d['prefix_tokens'],
            validation=v, first8_train_ce=st.mean(r['ce'] for r in h[:8]), last8_train_ce=st.mean(r['ce'] for r in h[-8:]),
            median_preclip_grad=st.median(r['grad_norm'] for r in h), max_preclip_grad=max(r['grad_norm'] for r in h),
            clipped_updates=sum(r['grad_norm']>1 for r in h), max_context=max(r['max_context'] for r in h),
            contexts_over={str(k):sum(r['max_context']>k for r in h) for k in (8192,16384,24576)},
            changed_code_events=sum(r.get('changed_codes',0) for r in h),
            bf16_trainable_values_changed=last['bf16_trainable_values_changed'],
            trainable_parameters=last['trainable_parameters'], initialization=d['initialization'])
    for name in ('a_aqlm','b_aqlm'):
        projections = candidates[name]['build']['training']['projections']
        if len(projections) != 200:raise ValueError('Missing AQLM projections')
        ratios = {n:r['exported_bf16_mse']/r['initial_mse'] for n,r in projections.items()}
        calibration[name] = dict(projections=200, final_worse_than_initial=sum(v>1 for v in ratios.values()),
            worst_final_initial_ratios=sorted(ratios.items(),key=lambda kv:kv[1],reverse=True)[:10],
            by_role={role:dict(n=sum(r['role']==role for r in projections.values()),
                worse=sum(r['role']==role and ratios[n]>1 for n,r in projections.items()),
                median_ratio=st.median(ratios[n] for n,r in projections.items() if r['role']==role))
                for role in ('gdn','mlp','attention')})
    for name in ('a_block1','a_block4','b_block1','b_block4'):
        windows = candidates[name]['build']['training']['windows']
        calibration[name] = dict(windows=len(windows),
            validation_improved=sum(w['validation_nmse_after']<w['validation_nmse_before_or_resume'] for w in windows),
            median_validation_ratio=st.median(w['validation_nmse_after']/w['validation_nmse_before_or_resume'] for w in windows),
            changed_packed_bytes=sum(sum(w['changed_packed_code_bytes'].values()) for w in windows))
    return dict(round=51,status='COMPLETE_REVIEWED_NO_CLEAR_FRONTIER',new_exports=len(sizes),
        measured_panels=len(panels),supplied_excerpts=sum(len(f['examples']) for f in failures.values()),
        sizes=sizes,panels=panels,training=training,calibration=calibration,confirmation=confirmations,
        limitations=['No full raw generations or model weights supplied; no whole-output regrade or independent artifact hash verification.',
            'Three development seeds share63 questions; seed5101 selected nominees.',
            'Validation CE uses only8 held-out teacher-forced examples at8k.',
            'Failure excerpts are10 deterministic wrong samples per panel, not unbiased prevalence estimates.',
            'BF16 trainable-value changes are not necessarily changes in unique decoded forward weights.'])


def review(folder, destination):
    folder=Path(folder); destination=Path(destination)
    sources={n:folder/n for n in ('evidence.json','failure-examples.json','final-evidence.txt','round51-analysis-details.tar.gz')}
    evidence=json.loads(sources['evidence.json'].read_text()); failures=json.loads(sources['failure-examples.json'].read_text())
    final=sources['final-evidence.txt'].read_text()
    if 'ROUND51 COMPLETE' not in final:raise ValueError('Wrong final text')
    archive=read_archive(sources['round51-analysis-details.tar.gz'])
    metrics=derive(evidence,failures,archive)
    selected={k:[next(r for r in failures[k]['examples'] if r['example_id']==i) for i in ids] for k,ids in CASES.items()}
    inputs={n:dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for n,p in sources.items()}
    if destination.name=='runtime':raise ValueError('Do not overwrite runtime evidence')
    destination.mkdir(parents=True,exist_ok=True)
    for name,obj in [('reviewed-evidence.json',evidence),('reviewed-metrics.json',metrics),
        ('reviewed-failure-excerpts.json',selected),('review-inputs.json',inputs)]:
        (destination/name).write_text(json.dumps(obj,indent=2)+'\n')
    (destination/'reviewed-final-evidence.txt').write_text(final)
    print(json.dumps({k:metrics[k] for k in ('status','new_exports','measured_panels','supplied_excerpts')},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--destination',type=Path,default=Path('experiments/rounds/r51_dense_contest'))
    args=parser.parse_args();review(args.folder,args.destination)
