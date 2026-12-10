"""Run unfinished two-filter CartPole DDPG jobs on separate CPU workers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from zipfile import is_zipfile

import numpy as np

import KAN_CartPole_continuous_HPC as trainer
from cartpole_support import MAX_EPISODE_STEPS


def complete(inp, output_dir):
    actor, critic, trials = trainer.result_paths(inp, output_dir)
    try:
        lengths = np.load(trials, allow_pickle=False)
        valid_lengths = np.all(
            (lengths >= 1) & (lengths <= MAX_EPISODE_STEPS)
        )
        return (
            lengths.shape == (trainer.N_episodes,)
            and valid_lengths
            and is_zipfile(actor)
            and is_zipfile(critic)
        )
    except (OSError, ValueError, EOFError):
        return False


def run_job(inp, output_dir, logs):
    width = trainer.NETWORK_WIDTHS[inp % len(trainer.NETWORK_WIDTHS)]
    run = inp // len(trainer.NETWORK_WIDTHS)
    label = f'N={width}, Run={run}'
    if complete(inp, output_dir):
        return True
    print(f'Started {label}', flush=True)
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
    command = [sys.executable, trainer.__file__, '--job', str(inp), '--threads', '1',
               '--output-dir', str(output_dir)]
    with (logs / f'{label}.log').open('a') as log:
        print(f'Started {label}', file=log, flush=True)
        result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    success = result.returncode == 0 and complete(inp, output_dir)
    print(f'{"Completed" if success else "Failed"} {label}', flush=True)
    return success


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output-dir', type=Path, default=trainer.DEFAULT_OUTPUT_DIR)
    parser.add_argument('--dry-run', action='store_true', help='List unfinished jobs without starting them')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')

    output_dir = args.output_dir.resolve()
    jobs = sorted(
        range(trainer.N_jobs),
        key=lambda inp: (-(inp % len(trainer.NETWORK_WIDTHS)), inp),
    )
    if args.dry_run:
        pending = [inp for inp in jobs if not complete(inp, output_dir)]
        print(f'{trainer.N_jobs - len(pending)}/{trainer.N_jobs} complete. Pending job indices: {pending}')
        return 0

    logs = output_dir / 'DDPG_Sweep'
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / 'sweep.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f'a sweep is already running in {output_dir}')
        pending = [inp for inp in jobs if not complete(inp, output_dir)]
        print(f'{trainer.N_jobs - len(pending)}/{trainer.N_jobs} complete. '
              f'Starting {len(pending)} unfinished jobs with {args.workers} workers.', flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(lambda inp: run_job(inp, output_dir, logs), pending))
        print(f'{sum(results)}/{len(results)} pending jobs completed.', flush=True)
        return 0 if all(results) else 1


if __name__ == '__main__':
    sys.exit(main())
