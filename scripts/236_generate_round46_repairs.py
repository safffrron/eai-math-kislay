#!/usr/bin/env python3
"""Actual teacher continuations: equal-budget blind/witness diagnostic + verification."""
import argparse
import importlib.metadata
import json
import re
from eaimath import frontier46 as f


def assess(text, token_ids, finish_reason, expected):
    from eaimath.answers import extract_boxed, answers_match
    content = text.rsplit('</think>', 1)[-1]
    answer = extract_boxed(content)
    correct = bool(answer is not None and answers_match(answer, expected))
    # Exclude incomplete/answer-only copies. This is still not proof checking.
    reasoning = text.split('</think>', 1)[0]
    complete = finish_reason == 'stop' and '</think>' in text
    accepted = (correct and complete and len(token_ids) >= 32 and len(reasoning.strip()) >= 80
                and len(re.findall(r'\\boxed\s*\{', content)) == 1)
    return dict(prediction=answer, correct=correct, accepted=accepted, finished=finish_reason != 'length')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('band', choices=('b', 'c'))
    p.add_argument('--gpu-memory-utilization', type=float, default=.92)
    p.add_argument('--max-num-seqs', type=int, default=32)
    args = p.parse_args()
    jobs_path = f.DATA/f'jobs_{args.band}.jsonl'
    jobs = f.read_rows(jobs_path)
    root = f.EVIDENCE/f'repairs_{args.band}'
    contract = dict(jobs_sha=f.sha(jobs_path), source=str(f.SOURCE), max_tokens=f.REPAIR_TOKENS,
                    temperature=1., top_p=.95, top_k=20, presence_penalty=1.5, repetition_penalty=1.)
    root.mkdir(parents=True, exist_ok=True)
    if (root/'contract.json').exists():
        if json.loads((root/'contract.json').read_text()) != contract:
            raise ValueError('Repair generation contract changed')
    else:
        f.atomic_json(root/'contract.json', contract)
    output = root/'generations.jsonl'
    results = f.read_rows(output) if output.exists() else []
    done = {r['job_id'] for r in results}
    expected = {r['job_id'] for r in jobs}
    if len(expected) != len(jobs) or len(done) != len(results) or not done <= expected:
        raise ValueError('Duplicate/foreign repair IDs')
    pending = [r for r in jobs if r['job_id'] not in done]
    if pending:
        from vllm import LLM, SamplingParams
        llm = LLM(model=str(f.SOURCE), dtype='bfloat16', tensor_parallel_size=1,
                  gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=args.max_num_seqs,
                  max_model_len=max(33000, max(len(r['teacher_ids']) for r in jobs)+f.REPAIR_TOKENS),
                  trust_remote_code=False, seed=f.SEED)
        for start in range(0, len(pending), 16):
            batch = pending[start:start+16]
            params = [SamplingParams(temperature=1., top_p=.95, top_k=20, min_p=0.,
                presence_penalty=1.5, repetition_penalty=1., max_tokens=f.REPAIR_TOKENS,
                seed=r['seed']) for r in batch]
            generated = llm.generate([dict(prompt_token_ids=r['teacher_ids']) for r in batch], params)
            if len(generated) != len(batch):
                raise RuntimeError('Incomplete repair generation batch')
            for job, result in zip(batch, generated):
                out = result.outputs[0]
                results.append(dict(job_id=job['job_id'], example_id=job['example_id'],
                    kind=job['kind'], attempt=job['attempt'], text=out.text, token_ids=list(out.token_ids),
                    finish_reason=out.finish_reason, **assess(out.text, out.token_ids, out.finish_reason, job['answer']),
                    runtime=dict(gpu_memory_utilization=args.gpu_memory_utilization,
                                 max_num_seqs=args.max_num_seqs, vllm_version=importlib.metadata.version('vllm'))))
            f.write_rows(output, results)
            print(f'[R46 repairs {args.band}] {len(results)}/{len(jobs)} cached; '
                  f'{sum(r["accepted"] for r in results)} accepted continuations', flush=True)
    if {r['job_id'] for r in results} != expected:
        raise RuntimeError('Missing repairs')
    if not output.exists():
        f.write_rows(output, results)
    f.atomic_json(root/'complete.json', dict(jobs=len(jobs), output_sha=f.sha(output), contract=contract))


if __name__ == '__main__':
    main()
