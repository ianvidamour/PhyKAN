"""Sweep widths of the tuned two-filter CartPole PPO policy at a fixed depth."""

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

from KAN_CartPole_continuous_HPC import NETWORK_WIDTHS
from KAN_CartPole_continuous_PPO import MAX_EPISODE_STEPS


# Data gathered for these sizes first, repeating for fewer trainable parameters.
# WIDTHS = [5, 6, 7, 8, 9, 10, 15, 20, 25, 30]
WIDTHS = [2, 3, 4]
EVAL_EPISODES = 20
TRAINER = Path(__file__).resolve().with_name('KAN_CartPole_continuous_PPO.py')


def run_folder(output_dir, job):
    width, seed = job
    return output_dir / f'N={width}, Seed={seed}'


def complete(job, output_dir, steps, hidden_layers, output_gains=False):
    folder = run_folder(output_dir, job)
    try:
        result = json.loads((folder / 'completed.json').read_text())
        return (
            result['steps'] == steps
            and result.get('hidden_layers', 3) == hidden_layers
            and result.get('output_gains', False) == output_gains
            and all((folder / name).is_file() for name in result['files'])
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def run_job(job, output_dir, steps, hidden_layers, output_gains=False):
    width, seed = job
    folder = run_folder(output_dir, job)
    folder.mkdir(exist_ok=True)
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
    command = [
        sys.executable, '-B', str(TRAINER), '--width', str(width), '--seed', str(seed),
        '--hidden-layers', str(hidden_layers), '--steps', str(steps), '--eval-episodes', str(EVAL_EPISODES),
        '--actor-init', 'orthogonal-steep', '--actor-init-gain', '1.3', '--output-dir', str(folder),
    ]
    if output_gains:
        command.append('--output-gains')
    print(f'Started {folder.name}', flush=True)
    start = monotonic()
    with (folder / 'training.log').open('a') as log:
        result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    variant = 'Output Gains, ' if output_gains else ''
    suffix = f'{variant}N={width}, Seed={seed}'
    network = folder / f'PPO Networks, {suffix}.pt'
    training = folder / f'PPO Training Trial Lengths, {suffix}.npy'
    evaluation = folder / f'PPO Evaluation Trial Lengths, {suffix}.npy'
    try:
        lengths = np.load(evaluation, allow_pickle=False)
        success = (result.returncode == 0 and is_zipfile(network) and training.is_file()
                   and lengths.shape == (EVAL_EPISODES,)
                   and np.all((lengths >= 0) & (lengths <= MAX_EPISODE_STEPS)))
    except (OSError, ValueError, EOFError):
        success = False
    if not success:
        print(f'Failed {folder.name}. See {folder / "training.log"}', flush=True)
        return False
    summary = {
        'steps': steps, 'width': width, 'seed': seed, 'elapsed_seconds': round(monotonic() - start, 1),
        'hidden_layers': hidden_layers,
        'output_gains': output_gains,
        'mean_evaluation': float(lengths.mean()), 'capped': int((lengths == MAX_EPISODE_STEPS).sum()),
        'files': [path.name for path in (network, training, evaluation)],
    }
    marker = folder / 'completed.tmp'
    marker.write_text(json.dumps(summary, indent=2) + '\n')
    marker.replace(folder / 'completed.json')
    print(f'Completed {folder.name} in {summary["elapsed_seconds"]:.1f}s, '
          f'mean {summary["mean_evaluation"]:.1f}, cap {summary["capped"]}/{EVAL_EPISODES}', flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--steps', type=int, default=100_000)
    parser.add_argument('--hidden-layers', type=int, choices=(1, 2, 3), default=3)
    parser.add_argument('--output-gains', action='store_true')
    parser.add_argument(
        '--widths',
        type=int,
        nargs='+',
        choices=sorted(set(NETWORK_WIDTHS) | set(WIDTHS)),
        default=WIDTHS,
    )
    parser.add_argument('--seeds', type=int, nargs='+', choices=range(10), default=range(10))
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if min(args.steps, args.workers) < 1:
        parser.error('steps and workers must be positive')
    sweep_name = 'Sweep' if args.hidden_layers == 3 else f'Sweep_{args.hidden_layers}L'
    results_dir = TRAINER.parent / 'PPO_Results'
    if args.output_gains:
        results_dir = results_dir / 'OutputGains'
    default_output_dir = results_dir / sweep_name
    output_dir = (args.output_dir or default_output_dir).resolve()
    if args.steps != 100_000 and output_dir == default_output_dir:
        parser.error('use a separate output directory for a different training budget')
    jobs = [(width, seed) for width in sorted(set(args.widths), reverse=True) for seed in sorted(set(args.seeds))]
    if args.dry_run:
        pending = [
            job for job in jobs
            if not complete(job, output_dir, args.steps, args.hidden_layers, args.output_gains)
        ]
        print(f'{len(jobs) - len(pending)}/{len(jobs)} complete. Pending width/seed pairs: {pending}')
        return 0
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / 'sweep.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f'a sweep is already running in {output_dir}')
        budget = output_dir / 'training_steps.txt'
        gains = output_dir / 'output_gains.txt'
        if gains.exists():
            if gains.read_text().strip() != str(args.output_gains):
                parser.error(f'{output_dir} uses a different output gain setting')
        elif args.output_gains and (budget.exists() or any(output_dir.glob('N=*, Seed=*'))):
            parser.error(f'{output_dir} already contains a sweep with standard outputs')
        depth = output_dir / 'hidden_layers.txt'
        if depth.exists():
            if depth.read_text().strip() != str(args.hidden_layers):
                parser.error(f'{output_dir} uses a different hidden-layer count')
        elif args.hidden_layers != 3:
            if budget.exists() or any(output_dir.glob('N=*, Seed=*')):
                parser.error(f'{output_dir} already contains a three-hidden-layer sweep')
            depth.write_text(f'{args.hidden_layers}\n')
        if budget.exists() and budget.read_text().strip() != str(args.steps):
            parser.error(f'{output_dir} uses a different training budget')
        budget.write_text(f'{args.steps}\n')
        if args.output_gains:
            gains.write_text(f'{args.output_gains}\n')
        pending = [
            job for job in jobs
            if not complete(job, output_dir, args.steps, args.hidden_layers, args.output_gains)
        ]
        print(f'{len(jobs) - len(pending)}/{len(jobs)} complete. '
              f'Starting {len(pending)} jobs with {args.workers} workers.', flush=True)
        worker = partial(
            run_job, output_dir=output_dir, steps=args.steps, hidden_layers=args.hidden_layers,
            output_gains=args.output_gains,
        )
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(worker, pending))
        return 0 if all(results) else 1


if __name__ == '__main__':
    sys.exit(main())
