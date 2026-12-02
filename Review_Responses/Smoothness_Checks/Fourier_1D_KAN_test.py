#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Measure the fit of a single PhyKAN edge to 1D Fourier targets."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure

from Fourier_1D import fourier_smoothness_test
from PhyKAN_Util_v2 import PhyKAN_v2


def fit_edge(Xtrain, Ytrain, Xtest, Ytest, Nfilters, seed, low_pass, high_pass, steps, lr):
    torch.manual_seed(seed)
    model = PhyKAN_v2([1, 1], Nfilters, low_pass, high_pass, lr=lr)
    for _ in range(steps):
        model.train(Xtrain, Ytrain, penalty=False, stability_penalty=False)

    model.eval()
    with torch.no_grad():
        train_mse = model.lossfn(model(Xtrain)[-1], Ytrain).item()
        test_mse = model.lossfn(model(Xtest)[-1], Ytest).item()
    return train_mse, test_mse


def plot_test_mse(alphas, filters, test_mse, output):
    fig = Figure(figsize=(8, 5), layout='constrained')
    ax = fig.subplots()
    heatmap = ax.imshow(test_mse, aspect='auto', cmap='viridis')
    ax.set_xticks(range(len(filters)), labels=filters)
    ax.set_yticks(range(len(alphas)), labels=[f'{alpha:g}' for alpha in alphas])
    ax.set_xlabel('Filters on the edge')
    ax.set_ylabel('Fourier decay exponent α')
    ax.set_title('Held-out fit error of a [1, 1] PhyKAN')
    fig.colorbar(heatmap, ax=ax, label='Mean test MSE across seeds')
    fig.savefig(output, dpi=150)


def run_test(args):
    folder = Path(__file__).resolve().parent
    low_pass = np.load(folder / 'LowFilterVals.npy')
    high_pass = np.load(folder / 'HighFilterVals.npy')
    Ncoeff = 100
    Ntrain = 256
    Ntest = 1024
    # The test grid is shifted by half a step so it shares no points with the training grid.
    x = np.concatenate((np.arange(Ntrain)/Ntrain, (np.arange(Ntest)+0.5)/Ntest))
    # Centre the inputs to use both sides of the PhyKAN input sigmoid.
    Xin = torch.tensor(2*x-1, dtype=torch.float32).unsqueeze(1)
    Xtrain, Xtest = Xin.split((Ntrain, Ntest))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    mean_test_mse = np.empty((len(args.alphas), len(args.filters)))
    with (args.output_dir / 'runs.csv').open('w', newline='') as run_file, \
         (args.output_dir / 'summary.csv').open('w', newline='') as summary_file:
        runs = csv.writer(run_file)
        summary = csv.writer(summary_file)
        runs.writerow(['alpha', 'filters', 'seed', 'steps', 'learning_rate', 'train_mse', 'test_mse'])
        summary.writerow(['alpha', 'filters', 'n_seeds', 'train_mse_mean', 'train_mse_sd',
                          'test_mse_mean', 'test_mse_sd'])

        for i, alpha in enumerate(args.alphas):
            # A seed defines the same target phases across all alpha values and filter counts.
            targets = []
            for seed in args.seeds:
                y = fourier_smoothness_test(x, Ncoeff, alpha, seed=seed)
                Yin = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
                targets.append(Yin.split((Ntrain, Ntest)))

            for j, Nfilters in enumerate(args.filters):
                errors = []
                for seed, (Ytrain, Ytest) in zip(args.seeds, targets):
                    error = fit_edge(Xtrain, Ytrain, Xtest, Ytest, Nfilters, seed,
                                     low_pass, high_pass, args.steps, args.lr)
                    if not np.isfinite(error).all():
                        raise RuntimeError(f'Non-finite MSE for alpha={alpha:g}, filters={Nfilters}, seed={seed}')
                    errors.append(error)
                    runs.writerow([alpha, Nfilters, seed, args.steps, args.lr, *error])

                train_mean, test_mean = np.mean(errors, axis=0)
                train_sd, test_sd = np.std(errors, axis=0, ddof=1)
                mean_test_mse[i, j] = test_mean
                summary.writerow([alpha, Nfilters, len(args.seeds), train_mean, train_sd, test_mean, test_sd])
                print(f'alpha={alpha:g}, filters={Nfilters:2d}, test MSE={test_mean:.4f} ± {test_sd:.4f}',
                      flush=True)

    plot_test_mse(args.alphas, args.filters, mean_test_mse, args.output_dir / 'test_mse.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--alphas', type=float, nargs='+', default=[1, 1.25, 1.5, 2, 3, 4],
                        help='Fourier decay exponents, with larger values giving smoother targets')
    parser.add_argument('--filters', type=int, nargs='+', default=[1, 2, 4, 8, 16, 32],
                        help='Filter counts to try on the single edge')
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(10)),
                        help='Seeds for the Fourier phases and model initialization')
    parser.add_argument('--steps', type=int, default=1000, help='Full-batch Adam steps per fit')
    parser.add_argument('--lr', type=float, default=0.01, help='Constant Adam learning rate')
    parser.add_argument('--output-dir', type=Path, default=Path('Fourier_1D_KAN_results'),
                        help='Directory for the run CSV, summary CSV and heatmap')
    args = parser.parse_args()
    if not np.isfinite(args.alphas).all():
        parser.error('--alphas must be finite')
    if min(args.filters) < 1 or args.steps < 1 or not np.isfinite(args.lr) or args.lr <= 0:
        parser.error('--filters, --steps and --lr must be positive')
    if len(set(args.seeds)) != len(args.seeds) or len(args.seeds) < 2 or min(args.seeds) < 0:
        parser.error('--seeds requires at least two distinct non-negative integers')
    torch.set_num_threads(1)
    run_test(args)
