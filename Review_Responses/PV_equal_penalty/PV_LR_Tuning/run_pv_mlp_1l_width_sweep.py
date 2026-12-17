#!/usr/bin/env python3
"""Sweep the original PV MLP widths at the rates selected for width 1000.

Run locally with --workers 10, or give each Slurm task one --job index and
run --summarise after the array finishes. Use --dry-run to list the mapping.
Use --widths 1000 for ten fresh repeats at width 1000 alone.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from itertools import product
import multiprocessing as mp
import os
from pathlib import Path
from statistics import mean, stdev

from run_pv_mlp_1l_lr_tuning import (
    EPISODES, EVALUATION_EPISODES, PV_DIR, VOLTAGE_BOUNDARY_PENALTY,
    Job, read_result, run_job, write_json,
)
from pv_support import MLP_NETWORK_WIDTHS


ACTOR_LR = 1e-5
CRITIC_LR = 3e-4
FIRST_TRAINING_SEED = 10
EVALUATION_SEED_OFFSET = 2000
OUTPUT_DIR = PV_DIR / 'HPC_Data' / 'Hyperparameter_Tuning' / 'MLPs' / '1L' / 'Width_Sweep'


def trial_path(output, job):
    return output / 'trials' / f'width_{job.width}' / f'seed_{job.seed:02d}.json'


def read_trial(job, path, episodes, evaluation_episodes):
    result = read_result(path, job)
    if (result['episodes'], result['evaluation_episodes']) != (episodes, evaluation_episodes):
        raise ValueError(f'{path} used different episode counts. Choose a separate output directory.')
    return result['score']


def run_trial(job, output, episodes, evaluation_episodes):
    path = trial_path(output, job)
    if path.exists():
        read_trial(job, path, episodes, evaluation_episodes)
        return 'reused'

    import torch

    torch.set_num_threads(1)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.log').open('a', buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            run_job(job, path, PV_DIR, episodes=episodes, evaluation_episodes=evaluation_episodes)
    score = read_trial(job, path, episodes, evaluation_episodes)
    return 'recorded a numerical failure' if score is None else 'completed'


def summarise(jobs, output, widths, training_seeds, episodes, evaluation_episodes):
    scores_by_width = {width: [] for width in widths}
    for job in jobs:
        score = read_trial(job, trial_path(output, job), episodes, evaluation_episodes)
        scores_by_width[job.width].append(score)

    results = []
    for width, scores in scores_by_width.items():
        finite_scores = [score for score in scores if score is not None]
        results.append({'width': width, 'actor_parameters': 6 * width + 1, 'scores': scores,
                        'mean_normalised_power': mean(finite_scores) if finite_scores else None,
                        'seed_sd': stdev(finite_scores) if len(finite_scores) > 1 else None,
                        'finite_runs': len(finite_scores)})

    width_suffix = '' if widths == MLP_NETWORK_WIDTHS else '_' + '-'.join(map(str, widths))
    path = output / f'sweep_summary{width_suffix}.json'
    write_json(path, {
        'hidden_layers': 1, 'voltage_boundary_penalty': VOLTAGE_BOUNDARY_PENALTY,
        'actor_lr': ACTOR_LR, 'critic_lr': CRITIC_LR, 'rates_selected_at_width': 1000,
        'episodes': episodes, 'evaluation_episodes': evaluation_episodes,
        'training_seeds': list(training_seeds),
        'evaluation_seeds': [EVALUATION_SEED_OFFSET + seed for seed in training_seeds],
        'results': results,
    })
    print(f'Saved {path}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--job', type=int, help='Run one zero-based array job')
    mode.add_argument('--summarise', action='store_true', help='Summarise existing trials')
    mode.add_argument('--dry-run', action='store_true', help='Print jobs without training')
    parser.add_argument('--widths', nargs='+', type=int, choices=MLP_NETWORK_WIDTHS, default=MLP_NETWORK_WIDTHS)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--episodes', type=int, default=EPISODES)
    parser.add_argument('--evaluation-episodes', type=int, default=EVALUATION_EPISODES)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    if min(args.workers, args.repeats, args.episodes, args.evaluation_episodes) < 1:
        parser.error('Worker, repeat and episode counts must be positive')
    widths = tuple(sorted(set(args.widths)))
    training_seeds = range(FIRST_TRAINING_SEED, FIRST_TRAINING_SEED + args.repeats)
    jobs = [Job(width, ACTOR_LR, CRITIC_LR, seed, EVALUATION_SEED_OFFSET + seed)
            for seed, width in product(training_seeds, widths)]
    if args.dry_run:
        for index, job in enumerate(jobs):
            print(index, job)
        return

    for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[variable] = '1'
    trial_settings = (args.output_dir, args.episodes, args.evaluation_episodes)
    if args.job is not None:
        if not 0 <= args.job < len(jobs):
            parser.error(f'--job must be between 0 and {len(jobs) - 1}')
        job = jobs[args.job]
        print(f'Width {job.width}, seed {job.seed}: {run_trial(job, *trial_settings)}', flush=True)
        return

    if not args.summarise:
        # Queue larger widths first to keep the tail of the local run short.
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as executor:
            running = {executor.submit(run_trial, job, *trial_settings): job
                       for job in sorted(jobs, key=lambda job: -job.width)}
            for count, future in enumerate(as_completed(running), start=1):
                job = running[future]
                print(f'[{count}/{len(jobs)}] Width {job.width}, seed {job.seed}: {future.result()}', flush=True)

    try:
        summarise(jobs, args.output_dir, widths, training_seeds, args.episodes, args.evaluation_episodes)
    except FileNotFoundError as error:
        parser.error(f'Finish the sweep before summarising. Missing {error.filename}')


if __name__ == '__main__':
    main()
