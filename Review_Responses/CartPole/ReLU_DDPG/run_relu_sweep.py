#!/usr/bin/env python3
"""Run unfinished ReLU CartPole DDPG jobs on separate CPU workers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from zipfile import is_zipfile

import numpy as np

import NN_CartPole_continuous_HPC_ReLU as trainer


TOTAL_JOBS = trainer.RUNS_PER_WIDTH * len(trainer.NETWORK_WIDTHS)
CPU_THREADS_PER_WORKER = 1


def complete(job_index, output_dir):
    actor, critic, trials = trainer.result_paths(job_index, output_dir)
    try:
        lengths = np.load(trials, allow_pickle=False)
        valid_lengths = np.all(
            (lengths >= 1) & (lengths <= trainer.MAX_EPISODE_STEPS)
        )
        return (
            lengths.shape == (trainer.EPISODE_COUNT,)
            and valid_lengths
            and is_zipfile(actor)
            and is_zipfile(critic)
        )
    except (OSError, ValueError, EOFError):
        return False


def run_job(job_index, output_dir, logs):
    network_width, run = trainer.job_setting(job_index)
    label = f'N={network_width}, Run={run}'
    if complete(job_index, output_dir):
        return True

    print(f'Started {label}', flush=True)
    environment = {
        **os.environ,
        'OMP_NUM_THREADS': str(CPU_THREADS_PER_WORKER),
        'MKL_NUM_THREADS': str(CPU_THREADS_PER_WORKER),
        'OPENBLAS_NUM_THREADS': str(CPU_THREADS_PER_WORKER),
    }
    command = [
        sys.executable,
        trainer.__file__,
        '--job',
        str(job_index),
        '--output-dir',
        str(output_dir),
    ]
    with (logs / f'{label}.log').open('a') as log:
        print(f'Started {label}', file=log, flush=True)
        result = subprocess.run(
            command,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )

    success = result.returncode == 0 and complete(job_index, output_dir)
    print(f'{"Completed" if success else "Failed"} {label}', flush=True)
    return success


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=trainer.DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='List unfinished jobs without starting them',
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')

    output_dir = args.output_dir.resolve()
    jobs = sorted(
        range(TOTAL_JOBS),
        key=lambda job_index: (
            -(job_index % len(trainer.NETWORK_WIDTHS)),
            job_index,
        ),
    )
    if args.dry_run:
        pending = [
            job_index
            for job_index in jobs
            if not complete(job_index, output_dir)
        ]
        print(
            f'{TOTAL_JOBS - len(pending)}/{TOTAL_JOBS} complete. '
            f'Pending job indices: {pending}'
        )
        return 0

    logs = output_dir / 'ReLU_Sweep_Logs'
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / 'sweep.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f'a sweep is already running in {output_dir}')

        pending = [
            job_index
            for job_index in jobs
            if not complete(job_index, output_dir)
        ]
        print(
            f'{TOTAL_JOBS - len(pending)}/{TOTAL_JOBS} complete. '
            f'Starting {len(pending)} unfinished jobs with '
            f'{args.workers} workers.',
            flush=True,
        )
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = list(
                pool.map(
                    lambda job_index: run_job(
                        job_index,
                        output_dir,
                        logs,
                    ),
                    pending,
                )
            )
        completed = sum(results)
        print(
            f'{completed}/{len(results)} pending jobs completed.',
            flush=True,
        )
        return 0 if all(results) else 1


if __name__ == '__main__':
    sys.exit(main())
