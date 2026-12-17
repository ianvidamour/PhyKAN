#!/usr/bin/env python3
"""Extend the matched-penalty PV MLP grids until all winning rates are interior."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import redirect_stderr, redirect_stdout
from decimal import Decimal
from fcntl import LOCK_EX, LOCK_NB, flock
from itertools import product
import multiprocessing as mp
import os
from pathlib import Path
from statistics import mean
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


PV_DIR = Path(__file__).resolve().parent
BUNDLE = 'PV_MLP_1L_LR_Expanded'
PREVIOUS = PV_DIR / 'HPC_Data' / 'Hyperparameter_Tuning' / 'MLPs' / '1L' / 'Learning_Rate' / 'Expanded'
OUTPUT = PV_DIR / 'HPC_Data' / 'Hyperparameter_Tuning' / 'MLPs' / '1L' / 'Learning_Rate' / 'Adaptive'


def extend_rates(values, winner):
    if min(values) < winner < max(values):
        return sorted(values)
    rate = Decimal(str(winner))
    decade = Decimal(1).scaleb(rate.adjusted())
    if winner == max(values):
        next_rate = 3 * decade if rate == decade else 10 * decade
    else:
        next_rate = 3 * decade / 10 if rate == decade else decade
    next_rate = float(next_rate)
    if next_rate <= 0 or next_rate == float('inf') or next_rate in values:
        raise ValueError(f'Cannot extend the rate grid beyond {winner:g}')
    return sorted([*values, next_rate])


def results_by_pair(records):
    return [
        {'actor_lr': actor_lr, 'critic_lr': critic_lr, 'scores': scores,
         'mean_score': mean(scores) if all(score is not None for score in scores) else None}
        for (actor_lr, critic_lr), scores in records.items()
    ]


def best_pair(entries):
    return max((entry for entry in entries if entry['mean_score'] is not None),
               key=lambda entry: entry['mean_score'])


def init_worker(bundle):
    sys.path.insert(0, str(bundle / 'PV_LR_Tuning'))
    import torch

    torch.set_num_threads(1)


def train_trial(bundle, width, actor_lr, critic_lr, seed, path):
    from run_pv_mlp_1l_lr_tuning import EPISODES, EVALUATION_EPISODES, Job, run_job

    log_path = path.with_suffix('.log')
    with log_path.open('a', buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        job = Job(width, actor_lr, critic_lr, seed, 1000 + seed)
        run_job(job, path, bundle, episodes=EPISODES, evaluation_episodes=EVALUATION_EPISODES)


def search_width(bundle, width):
    from run_pv_mlp_1l_lr_tuning import (
        EPISODES, EVALUATION_EPISODES, Job, TUNING_SEEDS, read_result, result_path, tuning_jobs, write_json,
    )

    def load_score(job, path):
        result = read_result(path, job)
        if (result['episodes'], result['evaluation_episodes']) != (EPISODES, EVALUATION_EPISODES):
            raise ValueError(f'Mismatched episode settings in {path}')
        if result['actor_parameters'] != 6 * width + 1:
            raise ValueError(f'Mismatched actor parameter count in {path}')
        return result['score']

    output = OUTPUT / f'width_{width}'
    records = {}
    for index, job in enumerate(tuning_jobs(width)):
        pair = (job.actor_lr, job.critic_lr)
        records.setdefault(pair, []).append(load_score(job, result_path(PREVIOUS, width, index)))

    round_number = 0
    while True:
        candidates = results_by_pair(records)
        winner = best_pair(candidates)
        actor_rates = sorted({pair[0] for pair in records})
        critic_rates = sorted({pair[1] for pair in records})
        next_actor_rates = extend_rates(actor_rates, winner['actor_lr'])
        next_critic_rates = extend_rates(critic_rates, winner['critic_lr'])
        interior = next_actor_rates == actor_rates and next_critic_rates == critic_rates
        summary = {'width': width, 'rounds_completed': round_number, 'interior': interior,
                   'actor_rates': actor_rates, 'critic_rates': critic_rates,
                   'selected': winner, 'candidates': candidates}
        write_json(output / 'summary.json', summary)
        print(f'Width {width}, round {round_number}: winner actor={winner["actor_lr"]:g}, '
              f'critic={winner["critic_lr"]:g}, mean power={winner["mean_score"]:.6f}, '
              f'interior={interior}', flush=True)
        if interior:
            return summary

        round_number += 1
        pending = [pair for pair in product(next_actor_rates, next_critic_rates) if pair not in records]
        round_dir = output / f'round_{round_number:03d}'
        round_dir.mkdir(parents=True, exist_ok=True)
        trials = [
            (Job(width, actor_lr, critic_lr, seed, 1000 + seed), round_dir / f'{index:03d}.json')
            for index, ((actor_lr, critic_lr), seed) in enumerate(product(pending, TUNING_SEEDS))
        ]
        missing = [(bundle, width, job.actor_lr, job.critic_lr, job.seed, path)
                   for job, path in trials if not path.is_file()]
        if missing:
            print(f'Width {width}, round {round_number}: {len(missing)} new trials, '
                  f'actor rates {next_actor_rates}, critic rates {next_critic_rates}', flush=True)
            yield missing
        for job, path in trials:
            records.setdefault((job.actor_lr, job.critic_lr), []).append(load_score(job, path))


def run_search(bundle, workers):
    from run_pv_mlp_1l_lr_tuning import (
        EPISODES, EVALUATION_EPISODES, TUNING_SEEDS, VOLTAGE_BOUNDARY_PENALTY, WIDTHS, write_json,
    )

    searches = {width: search_width(bundle, width) for width in WIDTHS}
    running = {}
    outstanding = {}
    completed = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'),
                             initializer=init_worker, initargs=(bundle,)) as executor:
        def advance(width):
            try:
                trials = next(searches[width])
            except StopIteration as done:
                completed[width] = done.value
                return
            outstanding[width] = len(trials)
            for trial in trials:
                running[executor.submit(train_trial, *trial)] = (width, trial[-1])

        for width in sorted(WIDTHS, reverse=True):
            advance(width)
        while running:
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in finished:
                width, path = running.pop(future)
                future.result()
                outstanding[width] -= 1
                print(f'Width {width}: recorded {path.parent.name}/{path.name}, '
                      f'{outstanding[width]} remaining in this round', flush=True)
                if not outstanding[width]:
                    advance(width)

    write_json(OUTPUT / 'adaptive_tuning_summary.json', {
        'hidden_layers': 1, 'voltage_boundary_penalty': VOLTAGE_BOUNDARY_PENALTY,
        'episodes': EPISODES, 'evaluation_episodes': EVALUATION_EPISODES,
        'training_seeds': list(TUNING_SEEDS), 'evaluation_seeds': [1000 + seed for seed in TUNING_SEEDS],
        'widths': completed,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=10)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[variable] = '1'

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / '.local_run.lock').open('a') as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            parser.error('The adaptive search is already running in this directory')
        with TemporaryDirectory(prefix='pv-mlp-lr-adaptive-') as temporary:
            with ZipFile(PV_DIR / f'{BUNDLE}.zip') as archive:
                archive.extractall(temporary)
            bundle = Path(temporary) / BUNDLE
            sys.path.insert(0, str(bundle / 'PV_LR_Tuning'))
            run_search(bundle, args.workers)


if __name__ == '__main__':
    main()
