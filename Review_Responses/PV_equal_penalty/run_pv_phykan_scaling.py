#!/usr/bin/env python3
"""Extend the original one-layer, six-filter PV PhyKAN to larger actor budgets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys
from time import monotonic

import torch


PV_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PV_DIR / 'PV_LR_Tuning'))

from pv_lr_models import train_and_evaluate
from pv_support import reward_kan_training
from run_pv_lr_followups import actor_parameters, write_json


def run_trial(job):
    width, seed, episodes, evaluation_episodes, output_dir = job
    torch.set_num_threads(1)
    actor_lr, critic_lr = 1e-3, 1e-2
    evaluation_seed = 4000 + seed
    count = actor_parameters(1, 6, width)
    path = output_dir / f'width_{width}_seed_{seed}.json'
    result = {
        'hidden_layers': 1,
        'filters_per_edge': 6,
        'width': width,
        'actor_parameters': count,
        'actor_lr': actor_lr,
        'critic_lr': critic_lr,
        'training_seed': seed,
        'evaluation_seed': evaluation_seed,
        'training_episodes': episodes,
        'evaluation_episodes': evaluation_episodes,
        'recorded_steps': 50,
        'voltage_boundary_penalty': -1.0,
        'reward_function': reward_kan_training.__name__,
        'clip_training_voltage': True,
        'clip_evaluation_voltage': False,
    }
    start = monotonic()
    try:
        score, trained_count = train_and_evaluate(
            1, 6, width, actor_lr, critic_lr, seed, evaluation_seed, PV_DIR,
            episodes=episodes, evaluation_episodes=evaluation_episodes,
            reward_function=reward_kan_training,
        )
    except FloatingPointError as error:
        result['error'] = str(error)
    else:
        if trained_count != count:
            raise ValueError(f'Expected {count} actor parameters, found {trained_count}')
        result['normalised_power'] = score
    result['elapsed_seconds'] = monotonic() - start
    write_json(path, result)
    print(f'{path.name}: {result.get("normalised_power", result.get("error"))}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--widths', type=int, nargs='+', default=(20, 56, 111))
    parser.add_argument('--seeds', type=int, nargs='+', default=(30, 31, 32))
    parser.add_argument('--episodes', type=int, default=2000)
    parser.add_argument('--evaluation-episodes', type=int, default=100)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if min(*args.widths, args.episodes, args.evaluation_episodes, args.workers) < 1:
        parser.error('Widths, episode counts, and worker count must be positive')
    if len(set(args.widths)) != len(args.widths) or len(set(args.seeds)) != len(args.seeds):
        parser.error('Widths and seeds must be unique')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(width, seed, args.episodes, args.evaluation_episodes, args.output_dir)
            for width, seed in product(args.widths, args.seeds)]
    if any((args.output_dir / f'width_{width}_seed_{seed}.json').exists()
           for width, seed, *_ in jobs):
        parser.error('A requested trial already has a record in the output directory')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for _ in pool.map(run_trial, jobs):
            pass


if __name__ == '__main__':
    main()
