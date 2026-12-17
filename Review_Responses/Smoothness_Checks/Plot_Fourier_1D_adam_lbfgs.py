#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plot the completed clean 1D Fourier Adam and L-BFGS sweep."""

import argparse
import csv
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from Fourier_result_paths import REVIEW_RESPONSES_ROOT, result_directory
from Plot_Fourier_1D_adam import MODELS, N_POINTS, SEEDS, plot_comparison, validate_grid


def load_comparison(path):
    samples = {model: defaultdict(dict) for model, *_ in MODELS}
    protocols = set()
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            model = row['model']
            if model == 'kan_shallow':
                continue
            budget, alpha = int(row['trainable_parameters']), float(row['alpha'])
            seed, mse = int(row['seed']), float(row['best_mse'])
            if seed in samples[model][budget, alpha] or not np.isfinite(mse) or mse <= 0:
                raise ValueError(f'Invalid or duplicate MSE for {(model, budget, alpha, seed)}.')
            samples[model][budget, alpha][seed] = mse
            protocols.add((int(row['adam_warmup_steps']), float(row['adam_warmup_lr'])))

    if len(protocols) != 1:
        raise ValueError(f'Expected one Adam warm-up protocol in {path}.')
    results = []
    for model, scores in samples.items():
        budgets = sorted({budget for budget, _ in scores})
        alphas = sorted({alpha for _, alpha in scores})
        if not scores or any(scores[key].keys() != SEEDS for key in product(budgets, alphas)):
            raise ValueError(f'Incomplete results for {model} in {path}.')
        percentiles = {
            budget: np.percentile([list(scores[budget, alpha].values()) for alpha in alphas],
                                  [25, 50, 75], axis=1)
            for budget in budgets
        }
        results.append((alphas, percentiles))
    validate_grid(results)
    return results, protocols.pop()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, nargs='?', default=result_directory(
        REVIEW_RESPONSES_ROOT, 'Fourier_1D_adam_lbfgs_results'))
    args = parser.parse_args()
    results, (steps, lr) = load_comparison(args.directory / 'runs.csv')
    output = args.directory / 'fit_mse_adam_lbfgs.png'
    subtitle = f'Clean 1D Fourier targets · {steps:,} full-batch Adam steps followed by L-BFGS'
    training_note = (f'Each fit used {N_POINTS:,} training points, 100 harmonics and an Adam '
                     f'warm-up learning rate of {lr:g}.')
    plot_comparison(output, results, subtitle=subtitle, training_note=training_note, best_mse=True)
    print(f'Saved {output}')
