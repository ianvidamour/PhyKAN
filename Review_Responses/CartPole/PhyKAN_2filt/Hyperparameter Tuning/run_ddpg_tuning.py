"""Shared learning-rate grid for the CartPole DDPG tuning scripts."""

import argparse
from importlib import import_module
from itertools import product
from pathlib import Path
import sys


NETWORK_SIZES = (('Small', 5), ('Medium', 10), ('Large', 30))
LEARNING_RATES = (1e-2, 5e-2, 1e-3, 5e-3, 1e-4)
REPEATS = range(1, 11)
OUTPUT_DIR = Path(__file__).resolve().parent


def main(trainer_module, variant, *, network_sizes=NETWORK_SIZES,
         learning_rates=LEARNING_RATES, trainer_dir=OUTPUT_DIR.parent,
         output_dir=OUTPUT_DIR):
    grid = tuple(product(network_sizes, learning_rates, learning_rates, REPEATS))
    parser = argparse.ArgumentParser(description=f'Tune CartPole DDPG learning rates ({variant}).')
    parser.add_argument('--job', type=int, choices=range(len(grid)), metavar='INDEX',
                        help=f'Run one job (0 to {len(grid) - 1}). Default is the full grid.')
    parser.add_argument('--dry-run', action='store_true', help='Print the selected jobs without training')
    parser.add_argument('--threads', type=int, help='Number of Torch threads per job')
    parser.add_argument('--output-dir', type=Path, default=output_dir)
    args = parser.parse_args()
    if args.threads is not None and args.threads < 1:
        parser.error('threads must be positive')

    if not args.dry_run:
        import numpy as np
        import torch

        sys.path.insert(0, str(trainer_dir))
        trainer = import_module(trainer_module)
        if args.threads is not None:
            torch.set_num_threads(args.threads)
            torch.set_num_interop_threads(1)
        args.output_dir.mkdir(parents=True, exist_ok=True)

    jobs = range(len(grid)) if args.job is None else (args.job,)
    for index in jobs:
        (size, width), actor_lr, critic_lr, run = grid[index]
        label = (f'CartPole DDPG {variant}, {size}, N={width}, '
                 f'Actor LR={actor_lr:.0e}, Critic LR={critic_lr:.0e}, Run={run}')
        print(f'Job {index}: {label}', flush=True)
        if args.dry_run:
            continue

        paths = (
            args.output_dir / f'Actor Network, {label}.pt',
            args.output_dir / f'Critic Network, {label}.pt',
            args.output_dir / f'Trial Lengths, {label}.npy',
        )
        # Use the same seed for a repeat across learning-rate pairs.
        np.random.seed(run)
        torch.manual_seed(run)
        trainer.train_run(width, paths, actor_lr=actor_lr, critic_lr=critic_lr, report_progress=True)
