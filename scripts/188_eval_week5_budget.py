#!/usr/bin/env python3
"""Full-vocabulary local screening, matching published TA prompt/sampling knobs.

Runs in the existing eai environment, not a certification of TA vLLM0.22 or
the remote API parser. Saves raw responses and local verifier scores.
"""
import argparse
import importlib.metadata
import json
from pathlib import Path

INSTRUCTION = ('Answer the following mathematics problem. \n'
    'Please reason step by step, but keep the reasoning concise. \n'
    'After reasoning, output the final answer on its own last line using exactly this format: \\boxed{X}, \n'
    'where X is the final mathematical answer. Generate \\boxed{X} exactly once. \n'
    'Do not write anything after that line.\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--examples', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--gpu-memory-utilization', type=float, default=.92)
    p.add_argument('--max-num-seqs', type=int, default=32)
    p.add_argument('--save-token-ids', action='store_true', help='Retain exact IDs for training-only rollout reuse')
    args = p.parse_args()
    if not 0 < args.gpu_memory_utilization <= 1 or args.max_num_seqs < 1:
        p.error('GPU memory utilization must be in (0, 1]; max-num-seqs must be positive')
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from eaimath.answers import extract_boxed, answers_match
    from eaimath.week5_container import file_sha
    rows = [json.loads(l) for l in args.examples.read_text().splitlines() if l.strip()][args.shard::args.shards]
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    prompts = [tokenizer.apply_chat_template([dict(role='user', content=INSTRUCTION+'\n\nProblem:\n'+r['problem'].strip())],
        tokenize=False, add_generation_prompt=True, enable_thinking=True) for r in rows]
    maxlen = max(33000, 32000+max(len(tokenizer(t, add_special_tokens=False)['input_ids']) for t in prompts))
    llm = LLM(model=args.model, dtype='bfloat16', tensor_parallel_size=1,
              gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=args.max_num_seqs, max_model_len=maxlen,
              trust_remote_code=False, seed=args.seed)
    params = [SamplingParams(temperature=1., top_p=.95, top_k=20, min_p=0.,
        presence_penalty=1.5, repetition_penalty=1., max_tokens=32000, seed=args.seed) for _ in rows]
    responses = llm.generate(prompts, params)
    results = []
    for row, response in zip(rows, responses):
        out = response.outputs[0]
        # Server reasoning parser returns the final content separately. Use the
        # post-thinking suffix for the local boxed check, but retain all text.
        content = out.text.rsplit('</think>', 1)[-1]
        answer = extract_boxed(content)
        results.append(dict(example_id=row['example_id'], problem=row['problem'], expected=row['answer'],
            prediction=answer, correct=bool(answer is not None and answers_match(answer, row['answer'])),
            text=out.text, finished=out.finish_reason != 'length', tokens=len(out.token_ids),
            finish_reason=out.finish_reason, stop_reason=out.stop_reason, final_token_ids=list(out.token_ids[-16:])))
        if args.save_token_ids:
            results[-1].update(prompt_token_ids=list(response.prompt_token_ids), generated_token_ids=list(out.token_ids))
    if len(results) != len(rows):
        raise RuntimeError('Incomplete output; do not mark shard complete')
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'generations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in results))
    summary = dict(n=len(results), correct=sum(r['correct'] for r in results),
        accuracy=sum(r['correct'] for r in results)/len(results),
        truncation=sum(not r['finished'] for r in results)/len(results),
        mean_tokens=sum(r['tokens'] for r in results)/len(results),
        source_sha256=file_sha(args.examples), seed_per_request=args.seed, max_tokens=32000,
        vocab_mask=False, dtype='bfloat16', max_model_len=maxlen,
        gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=args.max_num_seqs,
        vllm_version=importlib.metadata.version('vllm'),
        status='local full-vocab screen; NOT TA-runtime certification')
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
