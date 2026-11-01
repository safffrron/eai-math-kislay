#!/usr/bin/env python3
"""Use the R48 generation policy, with exact-identity reuse of retained controls."""
import argparse
import json
from eaimath import frontier49 as f


def reusable(saved, name, panel, memory, concurrency):
    from importlib.metadata import version
    artifact = f.package(name)/'model.safetensors'
    stat = artifact.stat()
    c = saved.get('contract', {})
    return (saved.get('n') == len(f.read_rows(f.DATA/(panel+'.jsonl')))
        and c.get('package') == str(artifact.resolve()) and c.get('bytes') == stat.st_size
        and c.get('mtime_ns') == stat.st_mtime_ns and c.get('examples') == f.sha(f.DATA/(panel+'.jsonl'))
        and c.get('seed') == (4520 if panel == 'contest_s4520' else f.SEED)
        and all(c.get(k) == v for k, v in dict(max_tokens=32000, temperature=1., top_p=.95,
            top_k=20, presence_penalty=1.5, repetition_penalty=1., thinking=True, dtype='bfloat16',
            vllm=version('vllm'), batch='dev32_then64; other64').items())
        and saved.get('gpu_memory_utilization') == memory and saved.get('max_num_seqs') == concurrency)


def evaluate(args):
    destination = f.EVIDENCE/(args.name+'_'+args.panel)
    reference = destination/'reuse.json'
    if reference.exists():
        source = f.panel_directory(args.name, args.panel)
        saved = json.loads((source/'summary.json').read_text())
        # A caller may change memory on resume. Completed evidence is not rerun;
        # original runtime provenance stays explicit in the summary.
        if not reusable(saved, args.name, args.panel, saved['gpu_memory_utilization'], saved['max_num_seqs']):
            raise ValueError('Referenced control no longer matches the frozen panel/model')
        return
    source = f.old.EVIDENCE/(args.name+'_'+args.panel)
    if args.name in f.CONTROLS and args.panel in f.PANELS and (source/'summary.json').exists() and (source/'generations.jsonl').exists():
        saved = json.loads((source/'summary.json').read_text())
        if reusable(saved, args.name, args.panel, args.gpu_memory_utilization, args.max_num_seqs):
            f.atomic_json(reference, dict(source=str(source), summary_sha256=f.sha(source/'summary.json'),
                reason='Identical package stat identity, panel SHA, seed, generation policy and runtime settings'))
            print(f'[R49] REUSED matching R48 {args.name}/{args.panel}; no new GPU generation', flush=True)
            return
    args.package = str(f.package(args.name))
    f.evaluation_module().evaluate(args)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name', choices=tuple(f.ARMS)+tuple(f.CONTROLS))
    p.add_argument('panel', choices=('dev', *f.PANELS, 'fresh1024'))
    p.add_argument('--gpu-memory-utilization', type=float, default=.9)
    p.add_argument('--max-num-seqs', type=int, default=32)
    a = p.parse_args()
    if not 0 < a.gpu_memory_utilization < 1 or a.max_num_seqs < 1:
        p.error('Invalid memory/concurrency')
    evaluate(a)
