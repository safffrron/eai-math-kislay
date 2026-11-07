#!/usr/bin/env python3
"""Archive owner-supplied R50 results separately from Pandu's live runtime.

No model, scorer, training input or live evaluation is changed. Failure samples
are not a census; manual mathematical findings are in FAILURE-REVIEW.md.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


PANELS = dict(dev=64, main=560, gsm=400, contest=63, contest_s4520=63, fresh256=256)
CASES = {
    'b_canonical_s384_dev': ['r50:math:prealgebra:1010', 'r50:math:algebra:353'],
    'b_teacher30k_s384_dev': ['r50:math:algebra:1584'],
    'c_uniform_teacher30k_s384_dev': ['r50:math:prealgebra:1010'],
    'b_canonical_s384_gsm': ['gsm43:main:41:3'],
    'c_teacher30k_s384_contest': ['hmmt_feb26:28', 'hmmt_feb26:6'],
    'b_parent_contest': ['hmmt_feb26:28'],
    'a_parent_contest': ['hmmt_feb26:6'],
    'a_teacher30k_s128_dev': ['r50:math:prealgebra:1010'],
    'a_teacher30k_s128_contest': ['hmmt_feb26:6'],
    'b_parent_fresh256': ['r50:math:counting_and_probability:484', 'r50:math:intermediate_algebra:62'],
    'c_qtip_fresh256': ['r50:math:number_theory:116', 'r50:math:counting_and_probability:484',
        'r50:math:intermediate_algebra:62', 'r50:math:counting_and_probability:582',
        'r50:math:intermediate_algebra:637', 'r50:math:intermediate_algebra:242'],
}


def derive(evidence, failures):
    if evidence['status'] != 'COMPLETE':
        raise ValueError('Expected complete R50 evidence, not partial or another round')
    candidates = evidence['candidates']
    if len(candidates) != 22 or sum(v['build'] is not None for v in candidates.values()) != 16:
        raise ValueError('Expected sixteen new exports and six controls')
    panels = {}; training = {}; margins = {}; samples = {}
    for name, value in candidates.items():
        build = value['build']
        if build:
            if build['candidate'] != name or not build['exact_roundtrip']:
                raise ValueError('Build identity/roundtrip mismatch: ' + name)
            margin = build['conservative_ceiling'] - build['charged_directory_bytes']
            if margin < 0 or build['status'] != 'SIZE_PASS':
                raise ValueError('Unexpected size rejection: ' + name)
            margins[name] = margin
            history = build['training']['history']; step = build['training']['step']
            if [r['step'] for r in history] != list(range(1, step + 1)):
                raise ValueError('Noncontiguous optimizer history: ' + name)
            if any(not math.isfinite(r[k]) for r in history for k in ('ce', 'grad_norm', 'lr')):
                raise ValueError('Nonfinite training statistics: ' + name)
            if step == 384:
                tokens = sum(r['prefix_tokens'] for r in history)
                contract = build['training']['contract']
                upper = step * contract['accum'] * contract['positions']
                training[build['recipe']['trajectory']] = dict(
                    steps=step, prefix_tokens=tokens, mean_prefix_per_exposure=tokens/(step*contract['accum']),
                    direct_label_upper_bound=upper, label_upper_bound_per_prefix_token=upper/tokens,
                    first16_train_ce=statistics.mean(r['ce'] for r in history[:16]),
                    last16_train_ce=statistics.mean(r['ce'] for r in history[-16:]),
                    median_preclip_grad_norm=statistics.median(r['grad_norm'] for r in history),
                    max_preclip_grad_norm=max(r['grad_norm'] for r in history),
                    clipped_updates=sum(r['grad_norm'] > 1 for r in history),
                    max_prefix=max(r['max_length'] for r in history),
                    updates_with_prefix_over={str(n):sum(r['max_length']>n for r in history)
                        for n in (8192, 16384, 24576)},
                    teacher_exposures=sum(r['teacher_rows'] for r in history),
                    peak_cuda_allocated_gib=build['training']['max_cuda_allocated']/2**30,
                    changed_weight_elements=build['training']['changed_weight_elements'],
                    trainable_parameters=build['training']['trainable_parameters'])
        for panel, result in value['panels'].items():
            n = result['n']; correct = result['correct']; key = name + '_' + panel
            if n != PANELS[panel] or not 0 <= correct <= n or not math.isclose(result['accuracy'], correct/n):
                raise ValueError('Panel count/accuracy mismatch: ' + key)
            if result['wrong_finished'] + result['wrong_truncated'] != n - correct:
                raise ValueError('Failure total mismatch: ' + key)
            sample = failures[key]
            if sample['total'] != n-correct or sample['truncated'] != result['wrong_truncated']:
                raise ValueError('Failure file differs from evidence: ' + key)
            if len(sample['examples']) != min(8, n-correct):
                raise ValueError('Unexpected failure sample size: ' + key)
            if any(r['correct'] for r in sample['examples']):
                raise ValueError('Correct response in failure sample: ' + key)
            samples[key] = dict(total_wrong=sample['total'], truncated=sample['truncated'],
                supplied_excerpts=len(sample['examples']))
        if all(p in value['panels'] for p in ('contest', 'contest_s4520')):
            pairs = [value['panels'][p] for p in ('contest', 'contest_s4520')]
            panels[name] = dict(contest_correct=sum(r['correct'] for r in pairs),
                contest_responses=126, unique_contest_questions=63,
                contest_wrong_truncated=sum(r['wrong_truncated'] for r in pairs),
                contest_wrong_finished=sum(r['wrong_finished'] for r in pairs),
                contest_mean_tokens=statistics.mean(r['mean_tokens'] for r in pairs),
                main_correct=value['panels']['main']['correct'], gsm_correct=value['panels']['gsm']['correct'],
                fresh_correct=value['panels'].get('fresh256',{}).get('correct'))
    for name, value in candidates.items():
        if not value['build']:continue
        parent = value['build']['recipe']['parent']
        for panel in set(value['panels']) - {'dev'}:
            flip = evidence['paired_flips'][name+'_'+panel]
            a = candidates[parent]['panels'][panel]; b = value['panels'][panel]
            if (flip['baseline'] != parent or flip['n'] != a['n'] or
                    flip['baseline_only']-flip['new_only'] != a['correct']-b['correct'] or
                    not 0 <= flip['baseline_only'] <= a['correct'] or
                    not 0 <= flip['new_only'] <= b['correct']):
                raise ValueError('Paired flip mismatch: ' + name + '_' + panel)
    for name in evidence['nomination']['selected']:
        if 'fresh256' not in candidates[name]['panels']:
            raise ValueError('Missing nominee confirmation: ' + name)
    if set(failures) != set(samples):raise ValueError('Extra failure panel not in evidence')
    return dict(round=50, status='COMPLETE_REVIEWED_NO_PROMOTION',
        measured_panels=len(samples), supplied_failure_excerpts=sum(r['supplied_excerpts'] for r in samples.values()),
        new_exports=16, controls=6, fresh_evaluations=len(evidence['nomination']['selected']),
        directory_margins=margins, training=training, panel_totals=panels, failure_samples=samples,
        limitations=['Supplied summaries and sampled excerpts, not a new full raw-generation regrade.',
            'Two contest seeds share63 mixed AIME/HMMT questions, not126 unique HMMT problems.',
            'Training CE first/last windows contain different examples; not held-out validation.',
            'Direct label counts are upper bounds, not measured counts of all sampled positions.',
            'Package hashes and exact-roundtrip flags are owner-supplied; no local full4B artifact access.',
            'Manual checker false negatives do not modify frozen scores or live scoring.'])


def review(evidence_path, failure_path, final_path, destination, log_path=None):
    sources = dict(evidence=Path(evidence_path), failures=Path(failure_path), final_text=Path(final_path))
    if log_path:sources['terminal_log'] = Path(log_path)
    evidence = json.loads(sources['evidence'].read_text())
    failures = json.loads(sources['failures'].read_text())
    final = sources['final_text'].read_text()
    if 'ROUND50 COMPLETE' not in final:raise ValueError('Wrong or incomplete final text')
    metrics = derive(evidence, failures)
    selected = {}
    for key, identifiers in CASES.items():
        rows = {r['example_id']:r for r in failures[key]['examples']}
        selected[key] = [rows[i] for i in identifiers]
    inputs = {key:dict(path=str(path), bytes=path.stat().st_size,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for key,path in sources.items()}
    if log_path:
        log = sources['terminal_log'].read_text()
        if final.strip() not in log:raise ValueError('Terminal collector output differs from final text')
    destination = Path(destination)
    if destination.name == 'runtime':raise ValueError('Review must not overwrite live runtime')
    destination.mkdir(parents=True,exist_ok=True)
    for name,data in [('reviewed-evidence.json',evidence), ('reviewed-metrics.json',metrics),
                      ('reviewed-failure-excerpts.json',selected), ('review-inputs.json',inputs)]:
        (destination/name).write_text(json.dumps(data,indent=2)+'\n')
    (destination/'reviewed-final-evidence.txt').write_text(final)
    print(json.dumps({k:metrics[k] for k in ('status','measured_panels','supplied_failure_excerpts',
                                          'new_exports','controls','fresh_evaluations')},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence',type=Path);parser.add_argument('failures',type=Path)
    parser.add_argument('final_text',type=Path);parser.add_argument('--log',type=Path)
    parser.add_argument('--destination',type=Path,default='experiments/rounds/r50_stronger_teacher')
    args=parser.parse_args()
    review(args.evidence,args.failures,args.final_text,args.destination,args.log)
