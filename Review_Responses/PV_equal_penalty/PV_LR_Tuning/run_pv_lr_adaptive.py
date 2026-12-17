#!/usr/bin/env python3
"""Extend the PV actor and critic learning-rate grids until their winners are interior."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import redirect_stderr, redirect_stdout
from decimal import Decimal
from fcntl import LOCK_EX, LOCK_NB, flock
from itertools import product
from math import isfinite
import multiprocessing as mp
import os
from pathlib import Path
from statistics import mean

from run_pv_lr_followups import (
    Job,
    MODELS,
    OUTPUT_DIR,
    PV_DIR,
    TUNING_SEEDS,
    actor_parameters,
    read_result,
    run_job,
    tuning_jobs,
    write_json,
    model_output_dir,
)


EPISODES = 2000
EVALUATION_EPISODES = 100


def extend_rates(rates, winner):
    if min(rates) < winner < max(rates):
        return rates
    # Continue the original decade spacing, removing float multiplication noise.
    boundary = Decimal(f'{winner:.12g}')
    decade = Decimal(1).scaleb(boundary.adjusted())
    if winner == max(rates):
        next_rate = 3 * decade if boundary == decade else 10 * decade
    else:
        next_rate = 3 * decade / 10 if boundary == decade else decade
    new_rate = float(next_rate)
    if not isfinite(new_rate) or new_rate <= 0 or new_rate in rates:
        raise ValueError(f'Cannot extend grid beyond {winner:g}')
    return sorted([*rates, new_rate])


def load_score(job, path):
    record = read_result(path, job)
    if (record['episodes'], record['evaluation_episodes']) != (EPISODES, EVALUATION_EPISODES):
        raise ValueError(f'Mismatched episode settings in {path}')
    depth, filters, _, _, _ = MODELS[job.model]
    if record['actor_parameters'] != actor_parameters(depth, filters, job.width):
        raise ValueError(f'Mismatched actor parameter count in {path}')
    score = record['score']
    if score is not None and not isfinite(score):
        raise ValueError(f'Non-finite saved score in {path}')
    return score


def search_model(model, base, output):
    records = {}
    for index, job in enumerate(tuning_jobs()):
        if job.model == model:
            pair = (job.actor_lr, job.critic_lr)
            records.setdefault(pair, []).append(load_score(
                job, model_output_dir(base, model) / 'tuning' / f'{index:03d}.json'
            ))

    round_number = 0
    width = MODELS[model][2]
    while True:
        candidates = [
            {'actor_lr': actor_lr, 'critic_lr': critic_lr, 'scores': scores,
             'mean_score': mean(scores) if all(score is not None for score in scores) else None}
            for (actor_lr, critic_lr), scores in records.items()
        ]
        winner = max((entry for entry in candidates if entry['mean_score'] is not None),
                     key=lambda entry: entry['mean_score'])
        actor_rates = sorted({pair[0] for pair in records})
        critic_rates = sorted({pair[1] for pair in records})
        next_actor = extend_rates(actor_rates, winner['actor_lr'])
        next_critic = extend_rates(critic_rates, winner['critic_lr'])
        interior = next_actor == actor_rates and next_critic == critic_rates
        summary = {'model': model, 'width': width, 'rounds_completed': round_number,
                   'interior': interior, 'actor_rates': actor_rates, 'critic_rates': critic_rates,
                   'selected': winner, 'candidates': candidates}
        model_output = model_output_dir(output, model)
        write_json(model_output / 'adaptive' / 'summary.json', summary)
        print(f'{model} round {round_number}: actor {winner["actor_lr"]:g}, '
              f'critic {winner["critic_lr"]:g}, mean power {winner["mean_score"]:.4%}, '
              f'interior={interior}', flush=True)
        if interior:
            return summary

        round_number += 1
        new_pairs = [pair for pair in product(next_actor, next_critic) if pair not in records]
        round_dir = model_output_dir(output, model) / 'adaptive' / f'round_{round_number:03d}'
        trials = [
            (Job(model, width, actor_lr, critic_lr, seed, 1000 + seed), round_dir / f'{index:03d}.json')
            for index, ((actor_lr, critic_lr), seed) in enumerate(product(new_pairs, TUNING_SEEDS))
        ]
        missing = [(job, path) for job, path in trials if not path.is_file()]
        if missing:
            print(f'{model} round {round_number}: {len(missing)} new trials', flush=True)
            yield missing
        for job, path in trials:
            records.setdefault((job.actor_lr, job.critic_lr), []).append(load_score(job, path))


def init_worker():
    import torch

    torch.set_num_threads(1)


def train_trial(job, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.log').open('a', buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        run_job(job, path, PV_DIR, episodes=EPISODES, evaluation_episodes=EVALUATION_EPISODES)


def run_search(base, output, workers):
    searches = {model: search_model(model, base, output) for model in MODELS}
    outstanding = {}
    running = {}
    completed = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'),
                             initializer=init_worker) as executor:
        def advance(model):
            try:
                trials = next(searches[model])
            except StopIteration as done:
                completed[model] = done.value
                return
            outstanding[model] = len(trials)
            for job, path in trials:
                running[executor.submit(train_trial, job, path)] = (model, path)

        for model in searches:
            advance(model)
        while running:
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in finished:
                model, path = running.pop(future)
                future.result()
                outstanding[model] -= 1
                print(f'{model} {path.parent.name}/{path.name} saved, '
                      f'{outstanding[model]} remaining in this round', flush=True)
                if not outstanding[model]:
                    advance(model)

    for model, summary in completed.items():
        write_json(model_output_dir(output, model) / 'adaptive' / 'adaptive_tuning_summary.json', {
            'episodes': EPISODES, 'evaluation_episodes': EVALUATION_EPISODES,
            'training_seeds': list(TUNING_SEEDS),
            'evaluation_seeds': [1000 + seed for seed in TUNING_SEEDS],
            'selected': summary['selected'], 'model': summary,
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-results', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--plan', action='store_true', help='List pending jobs without training')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[variable] = '1'

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / '.local_run.lock').open('a') as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            parser.error('The adaptive search is already running in this directory')
        if args.plan:
            for model in MODELS:
                for job, _ in next(search_model(model, args.base_results, args.output_dir), []):
                    print(job)
        else:
            run_search(args.base_results, args.output_dir, args.workers)


if __name__ == '__main__':
    main()
