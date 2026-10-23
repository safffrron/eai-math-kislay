#!/usr/bin/env python3
"""Restore this worker's model, then immediately execute its GPU task.

No reservation/dummy CUDA allocation. Each worker can progress independently;
CPU lossless decoding does not block another model's ready GPU evaluation.
"""
import argparse
import os
import signal
import sys
import time
from eaimath import frontier46 as f
from eaimath.frontier39 import script


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('restore_name', choices=f.ROSTER)
    p.add_argument('command', nargs=argparse.REMAINDER)
    args = p.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        p.error('A GPU worker command is required after --')
    began = time.monotonic()
    print(f'[R46 ready] {args.restore_name}: restore/cache check on CPU; '
          f'GPU{os.environ.get("CUDA_VISIBLE_DEVICES", "unset")} will start independently when ready', flush=True)
    script('235_prepare_round46').restore(args.restore_name)
    print(f'[R46 ready] restored in {time.monotonic()-began:.1f}s; starting GPU work now', flush=True)
    # The same process group and CUDA_VISIBLE_DEVICES survive exec; the runner
    # owns its termination, logging and exit status exactly as before.
    os.execvp(command[0], command)


def interrupted(signum, frame):
    raise KeyboardInterrupt('Stopped during restore; complete cached copies retained.')


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, interrupted)
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
