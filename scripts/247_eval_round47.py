#!/usr/bin/env python3
"""Reuse a fully written same-contract evaluation after interruption; otherwise use frozen evaluator."""
import json
from pathlib import Path
import sys
from eaimath import frontier47 as f
from eaimath.frontier39 import script


def main():
    def argument(k):return sys.argv[sys.argv.index(k)+1]
    dest=Path(argument('--output'));rows=f.read_rows(argument('--examples'))
    restored=json.loads((Path(argument('--model'))/'r47-restore.json').read_text())
    contract=dict(model=argument('--model'),package_sha=restored['sha256'],
                  data=f.sha(argument('--examples')),seed=int(argument('--seed')))
    if (dest/'r47-contract.json').exists() and json.loads((dest/'r47-contract.json').read_text())!=contract:
        raise ValueError('Evaluation resume identity changed')
    f.atomic_json(dest/'r47-contract.json',contract)
    if (dest/'summary.json').exists() and (dest/'generations.jsonl').exists():
        old=f.read_rows(dest/'generations.jsonl')
        if len(old)==len(rows) and {r['example_id'] for r in old}=={r['example_id'] for r in rows}:
            print('Reusing completed same-contract evaluation');return
    script('188_eval_week5_budget').main()


if __name__=='__main__':main()
