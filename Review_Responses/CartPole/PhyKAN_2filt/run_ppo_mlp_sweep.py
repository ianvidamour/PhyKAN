"""Sweep Tanh MLP PPO networks at PhyKAN-comparable parameter counts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic
from zipfile import is_zipfile

import numpy as np

from KAN_CartPole_continuous_PPO_MLP import mlp_parameter_count
from cartpole_support import MAX_EPISODE_STEPS


# Data gathered for these sizes first, repeating for fewer trainable parameters.
# WIDTHS = [13, 16, 18, 21, 23, 25, 38, 50, 62, 75]
WIDTHS = [6, 8, 11]
EVAL_EPISODES = 20
TRAINER = Path(__file__).resolve().with_name(
    'KAN_CartPole_continuous_PPO_MLP.py'
)
DEFAULT_OUTPUT_DIR = TRAINER.parent / 'PPO_Results' / 'MLP_Sweep'


def run_folder(output_dir, job):
    width, seed = job
    return output_dir / f'Parameters={mlp_parameter_count(width)}, Width={width}, Seed={seed}'


def complete(job, output_dir, steps):
    folder = run_folder(output_dir, job)
    try:
        result = json.loads((folder / 'completed.json').read_text())
        return (
            result['steps'] == steps
            and result['parameters'] == mlp_parameter_count(job[0])
            and all((folder / name).is_file() for name in result['files'])
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def run_job(job, output_dir, steps):
    width, seed = job
    folder = run_folder(output_dir, job)
    folder.mkdir(exist_ok=True)
    env = {
        **os.environ,
        'OMP_NUM_THREADS': '1',
        'MKL_NUM_THREADS': '1',
        'OPENBLAS_NUM_THREADS': '1',
    }
    command = [
        sys.executable,
        '-B',
        str(TRAINER),
        '--width',
        str(width),
        '--seed',
        str(seed),
        '--steps',
        str(steps),
        '--eval-episodes',
        str(EVAL_EPISODES),
        '--output-dir',
        str(folder),
    ]
    print(f'Started {folder.name}', flush=True)
    start = monotonic()
    with (folder / 'training.log').open('a') as log:
        result = subprocess.run(
            command,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    suffix = f'N={width}, Seed={seed}'
    network = folder / f'PPO Networks, {suffix}.pt'
    training = folder / f'PPO Training Trial Lengths, {suffix}.npy'
    evaluation = folder / f'PPO Evaluation Trial Lengths, {suffix}.npy'
    try:
        lengths = np.load(evaluation, allow_pickle=False)
        success = (
            result.returncode == 0
            and is_zipfile(network)
            and training.is_file()
            and lengths.shape == (EVAL_EPISODES,)
            and np.all((lengths >= 1) & (lengths <= MAX_EPISODE_STEPS))
        )
    except (OSError, ValueError, EOFError):
        success = False
    if not success:
        print(f'Failed {folder.name}. See {folder / "training.log"}', flush=True)
        return False
    summary = {
        'steps': steps,
        'parameters': mlp_parameter_count(width),
        'width': width,
        'seed': seed,
        'elapsed_seconds': round(monotonic() - start, 1),
        'mean_evaluation': float(lengths.mean()),
        'capped': int((lengths == MAX_EPISODE_STEPS).sum()),
        'files': [path.name for path in (network, training, evaluation)],
    }
    marker = folder / 'completed.tmp'
    marker.write_text(json.dumps(summary, indent=2) + '\n')
    marker.replace(folder / 'completed.json')
    print(
        f'Completed {folder.name} in {summary["elapsed_seconds"]:.1f}s, '
        f'mean {summary["mean_evaluation"]:.1f}, '
        f'cap {summary["capped"]}/{EVAL_EPISODES}',
        flush=True,
    )
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--steps', type=int, default=100_000)
    parser.add_argument(
        '--widths',
        type=int,
        nargs='+',
        default=WIDTHS,
    )
    parser.add_argument(
        '--seeds',
        type=int,
        nargs='+',
        choices=range(10),
        default=range(10),
    )
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if min(args.steps, args.workers) < 1:
        parser.error('steps and workers must be positive')
    if min(args.widths) < 1:
        parser.error('widths must be positive')
    if args.steps != 100_000 and args.output_dir.resolve() == DEFAULT_OUTPUT_DIR.resolve():
        parser.error('use a separate output directory for a different training budget')

    jobs = [
        (width, seed)
        for width in sorted(set(args.widths))
        for seed in sorted(set(args.seeds))
    ]
    output_dir = args.output_dir.resolve()
    if args.dry_run:
        pending = [
            job for job in jobs if not complete(job, output_dir, args.steps)
        ]
        print(
            f'{len(jobs) - len(pending)}/{len(jobs)} complete. '
            f'Pending width/seed pairs: {pending}'
        )
        for width in sorted(set(args.widths)):
            print(f'Width {width}: {mlp_parameter_count(width)} actor parameters')
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / 'sweep.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f'a sweep is already running in {output_dir}')
        budget = output_dir / 'training_steps.txt'
        if budget.exists() and budget.read_text().strip() != str(args.steps):
            parser.error(f'{output_dir} uses a different training budget')
        budget.write_text(f'{args.steps}\n')
        pending = [
            job for job in jobs if not complete(job, output_dir, args.steps)
        ]
        print(
            f'{len(jobs) - len(pending)}/{len(jobs)} complete. '
            f'Starting {len(pending)} jobs with {args.workers} workers.',
            flush=True,
        )
        worker = partial(run_job, output_dir=output_dir, steps=args.steps)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(worker, pending))
        return 0 if all(results) else 1


if __name__ == '__main__':
    sys.exit(main())
