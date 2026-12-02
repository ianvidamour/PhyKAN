#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plot how a single [1, 1] PhyKAN fit changes during training."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from Fourier_1D import fourier_smoothness_test
from PhyKAN_Util_v2 import PhyKAN_v2


def plot_fit(args):
    folder = Path(__file__).resolve().parent
    low_pass = np.load(folder / 'LowFilterVals.npy')
    high_pass = np.load(folder / 'HighFilterVals.npy')
    Ncoeff = 100
    Ntrain = 256
    Ntest = 1024
    xtrain = np.arange(Ntrain)/Ntrain
    # Include both endpoints in the plot and use the benchmark's midpoint grid for MSE.
    xplot = np.r_[0, (np.arange(Ntest)+0.5)/Ntest, 1]
    Xtrain = torch.tensor(2*xtrain-1, dtype=torch.float32).unsqueeze(1)
    Xplot = torch.tensor(2*xplot-1, dtype=torch.float32).unsqueeze(1)
    ytrain = fourier_smoothness_test(xtrain, Ncoeff, args.alpha, seed=args.seed)
    yplot = fourier_smoothness_test(xplot, Ncoeff, args.alpha, seed=args.seed)
    Ytrain = torch.tensor(ytrain, dtype=torch.float32).unsqueeze(1)
    Yplot = torch.tensor(yplot, dtype=torch.float32).unsqueeze(1)

    torch.manual_seed(args.seed)
    model = PhyKAN_v2([1, 1], args.filters, low_pass, high_pass, lr=args.lr)
    checkpoints = [*range(0, args.steps, args.plot_every), args.steps]
    fig, axes = plt.subplots(len(checkpoints), 1, figsize=(8, 2*len(checkpoints)+0.5),
                             sharex=True, sharey=True, layout='constrained')
    fig.suptitle(f'[1, 1] PhyKAN fit · α={args.alpha:g} · {args.filters} filters · seed {args.seed}')
    fig.supylabel('Function value')

    previous_step = 0
    for ax, step in zip(axes, checkpoints):
        model.train()
        for _ in range(previous_step, step):
            model.train(Xtrain, Ytrain, penalty=False, stability_penalty=False)
        previous_step = step

        model.eval()
        with torch.no_grad():
            prediction = model(Xplot)[-1]
            test_mse = model.lossfn(prediction[1:-1], Yplot[1:-1]).item()

        ax.plot(xplot, yplot, color='0.25', label='Fourier target')
        ax.plot(xplot, prediction.numpy().ravel(), color='tab:blue', label='PhyKAN prediction')
        ax.set_title(f'Step {step:,} · held-out MSE {test_mse:.4f}', loc='left')
        print(f'Step {step:,}: held-out MSE {test_mse:.4f}')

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
