#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plot how a single [1, 1] PhyKAN fit changes during training."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from Fourier_1D import fourier_smoothness_test
from Fourier_1D_KAN_test import fit_at_steps, fourier_grid, make_edge


def plot_fit(args):
    folder = Path(__file__).resolve().parent
    low_pass = np.load(folder / 'LowFilterVals.npy')
    high_pass = np.load(folder / 'HighFilterVals.npy')
    Ncoeff = 100
    x = fourier_grid()
    y = fourier_smoothness_test(x, Ncoeff, args.alpha, seed=args.seed)
    Xin = torch.tensor(x, dtype=torch.float32).unsqueeze(1)
    Yin = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

    model = make_edge(args.filters, args.seed, low_pass, high_pass, args.lr)
    checkpoints = [*range(0, args.steps, args.plot_every), args.steps]
    fig, axes = plt.subplots(len(checkpoints), 1, figsize=(8, 2*len(checkpoints)+0.5),
                             sharex=True, sharey=True, layout='constrained')
    fig.suptitle(f'[1, 1] PhyKAN fit · α={args.alpha:g} · {args.filters} filters · seed {args.seed}')
    fig.supylabel('Function value')

    for ax, (step, prediction, mse) in zip(axes, fit_at_steps(model, Xin, Yin, checkpoints)):
        ax.plot(x, y, color='0.25', label='Fourier target')
        ax.plot(x, prediction.numpy().ravel(), color='tab:blue', label='PhyKAN prediction')
        ax.set_title(f'Step {step:,} · in-sample MSE {mse:.6g}', loc='left')
        print(f'Step {step:,} · in-sample MSE {mse:.6g}')

    axes[0].legend(loc='upper right')
    axes[-1].set_xlim(0, 1)
    axes[-1].set_xlabel('x')
    if args.output is None:
        plt.show()
    else:
        fig.savefig(args.output, dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--alpha', type=float, default=2, help='Fourier decay exponent')
    parser.add_argument('--filters', type=int, default=8, help='Number of filters on the edge')
    parser.add_argument('--seed', type=int, default=0, help='Seed for Fourier phases and model initialization')
    parser.add_argument('--steps', type=int, default=2000, help='Full-batch Adam steps')
    parser.add_argument('--plot-every', type=int, default=500, help='Steps between plotted snapshots')
    parser.add_argument('--lr', type=float, default=0.01, help='Constant Adam learning rate')
    parser.add_argument('--output', type=Path, help='Save the figure to this file for a headless run')
    args = parser.parse_args()
    if not np.isfinite(args.alpha) or args.seed < 0:
        parser.error('--alpha must be finite and --seed must be non-negative')
    if min(args.filters, args.steps, args.plot_every) < 1 or not np.isfinite(args.lr) or args.lr <= 0:
        parser.error('--filters, --steps, --plot-every and --lr must be positive')
    torch.set_num_threads(1)
    plot_fit(args)
