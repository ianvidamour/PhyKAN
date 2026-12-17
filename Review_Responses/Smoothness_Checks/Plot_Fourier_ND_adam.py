#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plot matched-depth ND Fourier comparisons from cached Adam checkpoints."""

import argparse
from itertools import product
from pathlib import Path
from statistics import median

from Fourier_ND_benchmark import (BUDGETS, DESIGN_SEED, N_HARMONICS, N_POINTS,
                                  THREE_HIDDEN_WIDTH_FIELDS, model_widths, read_runs)
from Fourier_result_paths import REVIEW_RESPONSES_ROOT, result_directory
from Plot_Fourier_1D_adam import LEARNING_RATE
from Plot_Fourier_KAN_MLP_comparison import ND_ALPHAS, ND_DEPTH_MODELS, plot_nd


SEEDS = (0, 1, 2)
SOURCE = 'Fourier_ND_depth_3hidden_results'


def load_checkpoint(path, steps):
    models = [model for _, group in ND_DEPTH_MODELS for model in group]
    cases = [(dim, budget, alpha, model) for dim, budgets in BUDGETS.items()
             for budget, alpha, model in product(budgets, ND_ALPHAS, models)]
    expected = {(*case, seed, steps) for case in cases for seed in SEEDS}
    design = (LEARNING_RATE, N_POINTS, N_HARMONICS, DESIGN_SEED)
    errors = read_runs(path, expected, design, THREE_HIDDEN_WIDTH_FIELDS, importing=True)
    if errors.keys() != expected:
        missing = sorted(expected - errors.keys())
        raise ValueError(f'{path}: {len(missing)} missing Adam checkpoint results, first {missing[0]}.')

    scores = {}
    seed_ranges = {}
    for case in cases:
        samples = [errors[*case, seed, steps] for seed in SEEDS]
        if min(samples) <= 0:
            raise ValueError(f'{path}: expected positive MSE on a log scale for {case}.')
        dim, budget, _, model = case
        size = model_widths(dim, budget, model).actual_parameters
        scores[case] = (size, len(SEEDS), median(samples))
        seed_ranges[case] = (min(samples), max(samples))
    return scores, seed_ranges


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, default=REVIEW_RESPONSES_ROOT)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--steps', type=int, default=8000)
    args = parser.parse_args()

    source = result_directory(args.source_dir, SOURCE)
    scores, seed_ranges = load_checkpoint(source / 'runs.csv', args.steps)
    output = args.output_dir or result_directory(args.source_dir, 'Fourier_ND_adam_comparison')
    output.mkdir(parents=True, exist_ok=True)
    destination = output / f'fit_mse_{args.steps}_steps.png'
    plot_nd(output, scores, destination=destination, adam_steps=args.steps, seed_ranges=seed_ranges)
    print(f'Saved {destination}')
