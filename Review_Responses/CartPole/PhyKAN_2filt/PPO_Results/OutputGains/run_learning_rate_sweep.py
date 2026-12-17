"""Tune actor and critic Adam rates for the width-4, one-layer PhyKAN PPO model."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
from functools import partial
from itertools import product
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from summarise_repeats import (
    EPISODE_LIMIT, EVALUATION_EPISODES, OUTPUTS, TRAINING_STEPS, results, verify_checkpoint,
)


TRAINER = OUTPUTS.parents[1] / 'KAN_CartPole_continuous_PPO.py'
SWEEP_DIR = OUTPUTS / 'Learning_Rate'
EXTENDED_SWEEP_DIR = OUTPUTS / 'Learning_Rate_Extended'
WIDTH = 4
DEPTH = 1
RATES = (0.0001, 0.001, 0.01)
EXTENDED_RATES = (0.005, 0.01, 0.03, 0.05, 0.1)
MIDPOINT_RATE = 0.001
REFERENCE_RATE = 0.01
SEEDS = range(10)


def run_folder(job, sweep_dir, *, width=WIDTH, depth=DEPTH, mlp=False):
    actor_lr, critic_lr, seed = job
    if not mlp and depth == DEPTH and actor_lr == critic_lr == MIDPOINT_RATE:
        return OUTPUTS / 'Sweep_1L' / f'N={width}, Seed={seed}'
    if not mlp and depth == DEPTH and actor_lr == critic_lr == REFERENCE_RATE:
        sweep_dir = SWEEP_DIR
    return sweep_dir / f'Actor LR={actor_lr:g}, Critic LR={critic_lr:g}' / f'Seed={seed}'


def completed_result(job, sweep_dir, *, width=WIDTH, depth=DEPTH):
    actor_lr, critic_lr, seed = job
    job_dir = run_folder(job, sweep_dir, width=width, depth=depth)
    baseline = depth == DEPTH and actor_lr == critic_lr == MIDPOINT_RATE
    marker = job_dir / ('completed.json' if baseline else 'completed.txt')
    if marker.is_file():
        return read_result(job, job_dir, width=width, depth=depth)
    if (job_dir / 'numerical_failure.txt').is_file():
        return seed_result(job, job_dir, evaluation=None)
    return None


def read_result(job, job_dir, *, width=WIDTH, depth=DEPTH, mlp=False):
    actor_lr, critic_lr, seed = job
    variant = '' if mlp else 'Output Gains, '
    suffix = f'{variant}N={width}, Seed={seed}'
    shape = [4] + [width] * depth + [1]
    checkpoint = torch.load(job_dir / f'PPO Networks, {suffix}.pt', weights_only=True)
    if mlp:
        assert checkpoint['steps'] == TRAINING_STEPS and checkpoint['value_scale'] == 1, job_dir
        assert checkpoint['shape'] == checkpoint['critic_shape'] == shape, job_dir
        assert 'actor_output_gains' not in checkpoint and 'critic_output_gains' not in checkpoint, job_dir
        for name in ('actor_filters', 'critic_filters'):
            expected_shapes = [
                size for inputs, outputs in zip(shape[:-1], shape[1:])
                for size in ((outputs, inputs), (outputs,))
            ]
            assert [tuple(tensor.shape) for tensor in checkpoint[name]] == expected_shapes, job_dir
            assert all(torch.isfinite(tensor).all() for tensor in checkpoint[name]), job_dir
    else:
        verify_checkpoint(job_dir, suffix, shape, shape, scale=1, critic_has_gains=True)
    for model, learning_rate in (('actor', actor_lr), ('critic', critic_lr)):
        groups = checkpoint[f'{model}_optimizer']['param_groups']
        assert groups and all(group['lr'] == learning_rate for group in groups), job_dir
    return seed_result(job, job_dir, results(job_dir, suffix))


def seed_result(job, job_dir, evaluation):
    actor_lr, critic_lr, seed = job
    return {
        'actor_lr': actor_lr,
        'critic_lr': critic_lr,
        'seed': seed,
        'status': 'completed' if evaluation is not None else 'numerical_failure',
        'mean_evaluation_steps': evaluation.mean() if evaluation is not None else None,
        'episodes_at_cap': int((evaluation == EPISODE_LIMIT).sum()) if evaluation is not None else None,
        'path': os.path.relpath(job_dir, OUTPUTS),
    }


def run_job(job, baseline_initialisation, sweep_dir, *, width=WIDTH, depth=DEPTH, mlp=False):
    actor_lr, critic_lr, seed = job
    job_dir = run_folder(job, sweep_dir, width=width, depth=depth, mlp=mlp)
    job_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
    trainer = TRAINER.with_stem(f'{TRAINER.stem}_MLP') if mlp else TRAINER
    command = [
        sys.executable, '-B', str(trainer), '--width', str(width), '--hidden-layers', str(depth),
        '--seed', str(seed), '--steps', str(TRAINING_STEPS), '--eval-episodes', str(EVALUATION_EPISODES),
        '--actor-lr', str(actor_lr), '--critic-lr', str(critic_lr), '--output-dir', str(job_dir),
    ]
    if not mlp:
        command.extend(('--actor-init', 'orthogonal-steep', '--actor-init-gain', '1.3', '--output-gains'))
    log_path = job_dir / 'training.log'
    with log_path.open('w') as log:
        process = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    if process.returncode:
        log_text = log_path.read_text()
        if ('is non-finite' in log_text and 'clip_grad_norm_' in log_text
                and (mlp or log_text.splitlines()[0] == baseline_initialisation[seed].rstrip('\n'))):
            (job_dir / 'numerical_failure.txt').write_text(log_text.splitlines()[-1] + '\n')
            print(f'Numerical failure at {job_dir.relative_to(OUTPUTS)}. See {log_path}', flush=True)
            return True
        print(f'Failed {job_dir.relative_to(OUTPUTS)}. See {log_path}', flush=True)
        return False

    with log_path.open() as log:
        assert log.readline() == baseline_initialisation[seed], job_dir
    result = read_result(job, job_dir, width=width, depth=depth, mlp=mlp)
    (job_dir / 'completed.txt').touch()
    print(
        f'Completed {job_dir.relative_to(OUTPUTS)}. '
        f'Mean {result["mean_evaluation_steps"]:.1f}, cap {result["episodes_at_cap"]}/{EVALUATION_EPISODES}',
        flush=True,
    )
    return True


def write_csv(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarise(seed_rows, sweep_dir, rates):
    grid = []
    for actor_lr, critic_lr in product(rates, repeat=2):
        group = [row for row in seed_rows if (row['actor_lr'], row['critic_lr']) == (actor_lr, critic_lr)]
        evaluated = [row for row in group if row['status'] == 'completed']
        durations = np.array([row['mean_evaluation_steps'] for row in evaluated])
        capped = np.array([row['episodes_at_cap'] for row in evaluated])
        assert len(group) == len(SEEDS) and np.isfinite(durations).all()
        grid.append({
            'actor_lr': actor_lr,
            'critic_lr': critic_lr,
            'seeds': len(group),
            'evaluated_seeds': len(evaluated),
            'numerical_failures': len(group) - len(evaluated),
            'fully_capped_seeds': int((capped == EVALUATION_EPISODES).sum()),
            'mean_evaluation_steps': durations.mean() if durations.size else None,
            'seed_sd_evaluation_steps': durations.std(ddof=1) if durations.size > 1 else None,
            'capped_evaluation_episodes': int(capped.sum()),
        })
    write_csv(sweep_dir / 'seed_results.csv', seed_rows)
    write_csv(sweep_dir / 'grid_summary.csv', grid)
    for row in grid:
        duration = row['mean_evaluation_steps']
        mean = f'{duration:.1f} mean steps' if duration is not None else 'no evaluation episodes'
        print(f'Actor LR {row["actor_lr"]:g}, critic LR {row["critic_lr"]:g}: '
              f'{row["fully_capped_seeds"]}/{row["seeds"]} fully capped seeds, {mean}, '
              f'{row["numerical_failures"]} numerical failures')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--extended', action='store_true', help='Run the expanded five-rate grid')
    parser.add_argument('--dry-run', action='store_true')
    options = parser.parse_args()
    if options.workers < 1:
        parser.error('workers must be positive')
    torch.set_num_threads(1)
    rates = EXTENDED_RATES if options.extended else RATES
    sweep_dir = EXTENDED_SWEEP_DIR if options.extended else SWEEP_DIR
    reference_rate = REFERENCE_RATE if options.extended else MIDPOINT_RATE
    jobs = [(actor_lr, critic_lr, seed) for seed in SEEDS for actor_lr, critic_lr in product(rates, repeat=2)]
    baseline = {}
    for seed in SEEDS:
        job = (reference_rate, reference_rate, seed)
        result = completed_result(job, sweep_dir)
        if result is None or result['status'] != 'completed':
            parser.error(f'missing verified reference result for seed {seed}')
        with (run_folder(job, sweep_dir) / 'training.log').open() as log:
            baseline[seed] = log.readline()
    if options.dry_run:
        pending = sum(completed_result(job, sweep_dir) is None for job in jobs)
        print(f'{len(jobs) - pending}/{len(jobs)} verified, including the {len(SEEDS)} reference runs.')
        return 0

    sweep_dir.mkdir(parents=True, exist_ok=True)
    with (sweep_dir / 'sweep.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('the learning rate sweep is already running')
        pending = [job for job in jobs if completed_result(job, sweep_dir) is None]
        print(f'Running {len(pending)} jobs with {options.workers} workers.', flush=True)
        with ThreadPoolExecutor(max_workers=options.workers) as pool:
            worker = partial(run_job, baseline_initialisation=baseline, sweep_dir=sweep_dir)
            succeeded = list(pool.map(worker, pending))
        if not all(succeeded):
            return 1
        seed_rows = [completed_result(job, sweep_dir) for job in jobs]
        assert all(row is not None for row in seed_rows)
        summarise(seed_rows, sweep_dir, rates)
    return 0


if __name__ == '__main__':
    sys.exit(main())
