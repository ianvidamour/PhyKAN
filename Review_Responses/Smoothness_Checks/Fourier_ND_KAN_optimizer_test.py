#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare Adam and L-BFGS training time on the 5D PhyKAN convergence case."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from matplotlib.figure import Figure

from Fourier_ND_KAN_width_test import fourier_data, make_model
from Fourier_result_paths import REVIEW_RESPONSES_ROOT, result_directory
from PhyKAN_Util_lbfgs import PhyKAN_LBFGS


FIELDS = ('optimizer', 'optimizer_calls', 'gradient_evaluations', 'elapsed_seconds', 'fit_mse')
TARGETS = (1e-3, 3e-4, 1.5e-4, 1.2e-4, 1e-4, 8e-5)


def fit_curve(name, model, x, y, output, *, adam_steps=None, time_limit=None):
    gradient_evals = 0
    calls = 0
    curve = []
    started = perf_counter()
    while True:
        if name == 'lbfgs' or calls % 50 == 0 or calls == adam_steps:
            with torch.no_grad():
                mse = model.lossfn(model(x)[-1], y).item()
            elapsed = perf_counter() - started
            if not np.isfinite(mse):
                raise RuntimeError(f'{name} reached non-finite MSE after {calls} calls.')
            row = (name, calls, gradient_evals, elapsed if calls else 0.0, mse)
            curve.append(row)
            output.writerow(row)
            if calls and calls % (10000 if name == 'adam' else 500) == 0:
                print(f'{name} · {calls:,} calls · {gradient_evals:,} gradient evaluations · '
                      f'{elapsed:.1f} s · MSE {mse:.6g}', flush=True)
            if calls == adam_steps or (time_limit is not None and elapsed >= time_limit):
                return curve
        model.train(x, y, penalty=False, stability_penalty=False)
        calls += 1
        gradient_evals += model.last_closure_evals if name == 'lbfgs' else 1


def write_thresholds(path, curves):
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('target_mse', *FIELDS))
        for target in TARGETS:
            for name, curve in curves.items():
                crossing = next((row for row in curve if row[-1] <= target), None)
                writer.writerow((target, *(crossing or (name, '', '', '', ''))))


def plot_curves(path, curves):
    fig = Figure(figsize=(10, 4.2), layout='constrained')
    axes = fig.subplots(1, 2, sharey=True)
    fig.suptitle('5D PhyKAN · [5, 4, 4, 1] · α=4 · seed 0')
    fig.supylabel('Best observed in-sample MSE')
    for ax, column, label in zip(axes, (3, 2), ('Wall-clock seconds', 'Gradient evaluations')):
        for (name, curve), color in zip(curves.items(), ('#17668b', '#a33b24')):
            best = np.minimum.accumulate([row[-1] for row in curve])
            counts = [row[column] for row in curve]
            ax.semilogy(counts, best, color=color, label='Adam' if name == 'adam' else 'L-BFGS')
        ax.set_xlabel(label)
        ax.set_xscale('symlog', linthresh=1 if column == 3 else 50)
        ax.grid(True, alpha=0.25)
    axes[0].legend()
    fig.savefig(path, dpi=180)


def run_test(args):
    torch.set_num_threads(1)
    x, y = fourier_data(5, 4.0, 0)
    adam = make_model(5, 4, 4, 0, 0.01)
    lbfgs = PhyKAN_LBFGS(
        adam.KANshape, 4, adam.low_pass_lookup.numpy(), adam.high_pass_lookup.numpy(),
        filter_alpha=adam.filter_alpha, filter_beta=adam.filter_beta,
        encode_alpha=adam.encode_alpha, encode_beta=adam.encode_beta,
        normalised_input=adam.normalised_input)
    lbfgs.load_state_dict(adam.state_dict())

    args.output_dir.mkdir(parents=True, exist_ok=True)
    curves = {}
    with (args.output_dir / 'runs.csv').open('x', newline='', buffering=1) as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        print(f'Running {args.adam_steps:,} Adam steps, then L-BFGS for the same wall time.', flush=True)
        curves['adam'] = fit_curve('adam', adam, x, y, writer, adam_steps=args.adam_steps)
        curves['lbfgs'] = fit_curve('lbfgs', lbfgs, x, y, writer,
                                    time_limit=curves['adam'][-1][3])
    write_thresholds(args.output_dir / 'time_to_target.csv', curves)
    plot_curves(args.output_dir / 'optimizer_comparison.png', curves)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--adam-steps', type=int, default=50000, help='Adam steps to set the time budget')
    parser.add_argument('--output-dir', type=Path,
                        default=result_directory(REVIEW_RESPONSES_ROOT,
                                                 'Fourier_ND_KAN_optimizer_results'),
                        help='Directory for the optimizer traces and comparison')
    args = parser.parse_args()
    if args.adam_steps < 1:
        parser.error('--adam-steps must be positive')
    run_test(args)
