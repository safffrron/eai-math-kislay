#!/usr/bin/env python3
"""Run the unmodified official eval.sh on one published Week05 submission.

Linux/CUDA only. uv creates the TA environments; the research eai environment
is not modified. Each invocation uses a fresh workspace, so no old success or
cached decompression can masquerade as a new verification. No form is submitted.
"""
import argparse
import csv
import getpass
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
EVALUATOR = 'https://github.com/apd10/CS6013Fall_ProjectEval.git'
REVISION = '31e1a8dc7da23ca8d0ce7b6b8f008bb6a5dbaa64'


def urls(target):
    return (f'https://github.com/safffrron/CS6013/tree/main/25M2111/Week05/Compression_{target}/Submission01',
            f'https://huggingface.co/safffrron/25M2111-Week05-Compression{target}-Submission01')


def evaluation_env(gpu, token):
    env = dict(os.environ)
    # Do not inherit research offline flags, an active venv, alternate uv targets,
    # evaluator dataset overrides, or Slack credentials. Downloads happen before
    # our independently offline-capable decompressor is invoked by eval.sh.
    for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_DATASETS_OFFLINE',
                'VIRTUAL_ENV', 'UV_PROJECT_ENVIRONMENT', 'UV_PYTHON', 'PYTHONPATH',
                'SLACK_WEBHOOK_URL', 'CONFIG', 'DATASET', 'WORK_ROOT', 'INTERACT',
                'VLLM_ENABLE_V1_MULTIPROCESSING'):
        env.pop(key, None)
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER='PCI_BUS_ID',
               GITHUB_USERNAME='safffrron', GITHUB_TOKEN=token, SLACK_LOG='0',
               MAX_NEW_TOKENS='32000', LIMIT='30', MAX_CONCURRENCY='30',
               VLLM_GPU_MEMORY_UTILIZATION='0.90', VLLM_MAX_NUM_SEQS='32',
               ORIGINAL_TEXT_GB='8.0585')
    return env


def read_result(path, target):
    if not path.is_file():
        return dict(verified=False, reason='Official results CSV was not created')
    with path.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        return dict(verified=False, reason='Expected one fresh official result row')
    row = rows[0]
    try:
        passed = (row['status'] == 'ok' and int(row['num_examples']) > 0
                  and 0 < float(row['size_frac']) <= target / 100
                  and row['roll'] == '25M2111'
                  and (row['github_url'], row['huggingface_url']) == urls(target))
    except (KeyError, ValueError):
        passed = False
    return dict(verified=passed, official_result=row)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('target', type=int, choices=(10, 20))
    p.add_argument('gpu', type=int, help='One FREE physical GPU; this run uses 90%% of it')
    args = p.parse_args()
    if not sys.platform.startswith('linux') or args.gpu < 0:
        p.error('Run on Pandu/Linux with a nonnegative physical GPU ID')
    for name in ('uv', 'git', 'curl', 'nvidia-smi'):
        if not shutil.which(name):
            p.error(f'Missing {name}; install it first (uv: python -m pip install uv)')
    token = os.environ.get('GITHUB_TOKEN') or getpass.getpass('GitHub token with read access to CS6013 (hidden): ')
    if not token.strip():
        p.error('The official evaluator requires a GitHub token; never paste it in chat')
    env = evaluation_env(args.gpu, token)
    parent = ROOT / '.work/week05-official'
    parent.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=f'compression{args.target}-', dir=parent))
    course = run / 'evaluator'
    print(f'Official verification workspace: {run}', flush=True)
    subprocess.run(['git', 'clone', '--depth', '1', '--branch', 'public-release', EVALUATOR, str(course)], check=True)
    revision = subprocess.check_output(['git', '-C', str(course), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != REVISION:
        raise RuntimeError(f'Official evaluator changed to {revision}; review before running; no verification claimed')
    gh, hf = urls(args.target)
    entry, results = course / 'entry.csv', course / 'Week05.results.csv'
    with entry.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['Name', 'Roll no.', 'Compression Target', 'GitHub URL', 'HuggingFace URL'])
        writer.writerow(['Local verification', '25M2111', f'{args.target}%', gh, hf])
    # Batch mode frees this invocation's server and downloaded copies on either
    # success or failure. Official logs/results remain; research weights do not
    # live under the cleanup target. Do not source environment.sh (has secrets).
    command = ['bash', 'eval.sh', str(entry), str(results), '--week', '5']
    print(f'Running official eval.sh on GPU {args.gpu}; no research-run lock. '
          'Separate uv environments; 30 public sample questions, not the hidden leaderboard.', flush=True)
    code = subprocess.run(command, cwd=course, env=env).returncode
    report = read_result(results, args.target)
    report['verified'] = report['verified'] and code == 0
    report.update(evaluator_commit=revision, exit_code=code, workspace=str(run),
                  target=args.target, gpu=args.gpu, max_new_tokens=32000,
                  gpu_memory_utilization=0.90, max_num_seqs=32,
                  note='Local official sample verification only; no form submission or hidden score implied')
    destination = ROOT / 'experiments/weekly/week05/runtime' / f'official-{args.target}-receipt.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    (run / 'receipt.json').write_text(json.dumps(report, indent=2) + '\n')
    destination.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)
    if not report['verified']:
        raise SystemExit('NOT VERIFIED. Send the receipt and the relevant error, with credentials redacted.')


if __name__ == '__main__':
    main()
