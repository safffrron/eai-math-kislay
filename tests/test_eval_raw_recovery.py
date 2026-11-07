import json
import sys
from types import SimpleNamespace

import pytest

from eaimath import answers, frontier48 as f
from eaimath.frontier39 import script


def raw_batch(rows, first=0, text=r'</think>\boxed{2}'):
    return [dict(example_id=row['example_id'], problem=row['problem'], expected=row['answer'],
                 text=text, finished=True, tokens=2, finish_reason='stop', stop_reason=None,
                 final_token_ids=[3, 4], runtime=dict(batch_start=first, memory_fraction=.9, max_num_seqs=32))
            for row in rows]


@pytest.fixture
def environment(tmp_path, monkeypatch):
    ev = script('251_eval_round48')
    monkeypatch.setattr(f, 'DATA', tmp_path / 'data')
    monkeypatch.setattr(f, 'EVIDENCE', tmp_path / 'evidence')
    monkeypatch.setattr(ev.md, 'version', lambda name: '0.19.1')
    monkeypatch.setattr(answers, '_math_verify', lambda: None)
    pkg = tmp_path / 'package'
    pkg.mkdir()
    (pkg / 'model.safetensors').write_bytes(b'test package')
    args = SimpleNamespace(name='candidate', panel='contest_s4520', package=pkg,
                           gpu_memory_utilization=.9, max_num_seqs=32)
    rows = [dict(example_id=str(i), problem='1+1?', answer='2') for i in range(63)]
    f.write_rows(f.DATA / (args.panel + '.jsonl'), rows)
    return ev, args, rows


def test_grader_failure_saves_every_response_and_recovers_without_gpu(environment, monkeypatch):
    ev, args, rows = environment
    monkeypatch.setattr(ev, 'ready', lambda *a: ('restored', 'sha'))

    class Tokenizer:
        def apply_chat_template(self, *a, **kw): return 'prompt'
        def __call__(self, *a, **kw): return {'input_ids': [1, 2]}

    calls = []

    class LLM:
        def __init__(self, **kw): pass
        def generate(self, prompts, params):
            calls.append(len(prompts))
            return [SimpleNamespace(outputs=[SimpleNamespace(text=r'</think>\boxed{2}', token_ids=[3, 4],
                       finish_reason='stop', stop_reason=None)]) for _ in prompts]

    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: Tokenizer())))
    monkeypatch.setitem(sys.modules, 'vllm', SimpleNamespace(LLM=LLM, SamplingParams=lambda **kw: kw))
    scored = []
    original = answers.answers_match

    def broken_grader(*a):
        scored.append(a)
        if len(scored) == 2: raise OverflowError('simulated grader failure')
        return True

    monkeypatch.setattr(answers, 'answers_match', broken_grader)
    with pytest.raises(OverflowError, match='simulated grader'):
        ev.evaluate(args)
    dest = f.EVIDENCE / 'candidate_contest_s4520'
    pending = dest / 'pending-generations.jsonl'
    assert len(f.read_rows(pending)) == 63
    assert not (dest / 'generations.jsonl').exists()

    def no_gpu(*a, **kw): raise AssertionError('Resume must not load a model')
    monkeypatch.setattr(ev, 'ready', no_gpu)
    monkeypatch.setattr(answers, 'answers_match', original)
    ev.evaluate(args)
    assert not pending.exists()
    assert len(f.read_rows(dest / 'generations.jsonl')) == 63
    summary = json.loads((dest / 'summary.json').read_text())
    assert summary['n'] == summary['correct'] == 63
    assert summary['contract']['seed'] == 4520
    assert summary['package_sha256'] == f.sha(args.package / 'model.safetensors')
    ev.evaluate(args)
    assert calls == [63]


def test_crash_after_result_commit_is_idempotent(environment, tmp_path, monkeypatch):
    ev, _, rows = environment
    rows = rows[:2]
    output = tmp_path / 'generations.jsonl'
    pending = tmp_path / 'pending-generations.jsonl'
    ev.atomic_rows(pending, raw_batch(rows))
    write = ev.atomic_rows

    def interrupted(path, data):
        write(path, data)
        raise RuntimeError('crash after commit')

    monkeypatch.setattr(ev, 'atomic_rows', interrupted)
    with pytest.raises(RuntimeError, match='after commit'):
        ev.grade_pending(rows, [], output, pending)
    assert pending.exists()
    assert len(f.read_rows(output)) == 2
    monkeypatch.setattr(ev, 'atomic_rows', write)
    before = output.read_bytes()
    assert len(ev.grade_pending(rows, f.read_rows(output), output, pending)) == 2
    assert output.read_bytes() == before
    assert not pending.exists()


def test_pending_batch_must_match_frozen_problem_and_answer(environment, tmp_path):
    ev, _, rows = environment
    output = tmp_path / 'generations.jsonl'
    pending = tmp_path / 'pending-generations.jsonl'
    raw = raw_batch(rows)
    raw[0]['expected'] = '3'
    ev.atomic_rows(pending, raw)
    with pytest.raises(ValueError, match='frozen panel'):
        ev.grade_pending(rows, [], output, pending)
    assert pending.exists() and not output.exists()


def test_replayed_dev32_preserves_predeclared_early_stop(environment, monkeypatch):
    ev, args, rows = environment
    args.panel = 'dev'
    f.write_rows(f.DATA / 'dev.jsonl', rows)
    dest = f.EVIDENCE / 'candidate_dev'
    raw = raw_batch(rows[:32], text='no boxed answer')
    for row in raw:
        row.update(finished=False, finish_reason='length')
    ev.atomic_rows(dest / 'pending-generations.jsonl', raw)
    def no_gpu(*a, **kw): raise AssertionError('Collapsed dev must not load a model')
    monkeypatch.setattr(ev, 'ready', no_gpu)
    ev.evaluate(args)
    summary = json.loads((dest / 'summary.json').read_text())
    assert summary['n'] == 32 and summary['status'] == 'COLLAPSED_DEV32'
