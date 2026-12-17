#!/usr/bin/env python3
"""Test single-hidden-layer PV MLPs with the matched −1 boundary penalty."""

import argparse
from pathlib import Path
import sys

import torch


PV_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PV_DIR / 'PV_LR_Tuning'))

from pv_lr_models import train_and_evaluate
from run_pv_lr_followups import actor_parameters, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--widths', type=int, nargs='+', default=(10, 100, 1000))
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--evaluation-episodes', type=int, default=100)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--evaluation-seed', type=int, default=1000)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if min(*args.widths, args.episodes, args.evaluation_episodes) < 1:
        parser.error('Widths and episode counts must be positive')
    if args.output.exists():
        parser.error(f'Output already exists: {args.output}')

    torch.set_num_threads(1)
    depth = 1
    actor_lr = 1e-4
    critic_lr = 1e-3
    results = []
    for width in args.widths:
        print(f'Training MLP with {depth} hidden layer and width {width}', flush=True)
        score, count = train_and_evaluate(
            depth, None, width, actor_lr, critic_lr, args.seed, args.evaluation_seed,
            PV_DIR, episodes=args.episodes, evaluation_episodes=args.evaluation_episodes,
        )
        expected_count = actor_parameters(depth, None, width)
        if count != expected_count:
            raise ValueError(f'Expected {expected_count} actor parameters, found {count}')
        results.append({'width': width, 'actor_parameters': count, 'normalised_power': score})
        print(f'Width {width}, mean normalised power: {score:.6f}', flush=True)

    write_json(args.output, {
        'hidden_layers': depth,
        'voltage_boundary_penalty': -1.0,
        'actor_lr': actor_lr,
        'critic_lr': critic_lr,
        'training_seed': args.seed,
        'evaluation_seed': args.evaluation_seed,
        'training_episodes': args.episodes,
        'evaluation_episodes': args.evaluation_episodes,
        'results': results,
    })


if __name__ == '__main__':
    main()
