#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plot cached 1D Fourier Adam fits at matched trainable parameter counts."""

import argparse
import csv
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, LogLocator

from Fourier_result_paths import REVIEW_RESPONSES_ROOT, result_directory


MODELS = (
    ('kan_shallow', 'Single-edge PhyKAN', 'Fourier_1D_KAN_results_12x12', 'filters', '#172b45', '-', 'o'),
    ('kan_hidden', 'Two-edge PhyKAN', 'Fourier_1D_KAN_hidden_results_12x10', 'filters', '#416b9a', '--', 'v'),
    ('sigmoid', 'Sigmoid MLP', 'Fourier_1D_MLP_sigmoid_results_12x12', 'width', '#107f79', '-', 's'),
    ('silu', 'SiLU MLP', 'Fourier_1D_MLP_results_12x12', 'width', '#a0592d', '-', '^'),
    ('relu', 'ReLU MLP', 'Fourier_1D_MLP_relu_results_12x12', 'width', '#895792', '-', 'D'),
)
SEEDS = set(range(10))
LEARNING_RATE = 0.01
N_POINTS = 1280


def load_checkpoint(path, size_column, steps):
    samples = defaultdict(dict)
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            if int(row['steps']) != steps:
                continue
            # Each filter has three trainable parameters, as does each hidden MLP unit.
            # For the two-edge PhyKAN, `filters` is already the total across both edges.
            alpha = float(row['alpha'])
            parameters = 3 * int(row[size_column])
            seed = int(row['seed'])
            mse = float(row['fit_mse'])
            key = (alpha, parameters)
            if (not np.isfinite(alpha) or parameters <= 0 or not np.isfinite(mse) or mse <= 0
                    or float(row['learning_rate']) != LEARNING_RATE or int(row['n_points']) != N_POINTS
                    or seed in samples[key]):
                raise ValueError(f'{path}: invalid fit at {key}, seed {seed}, step {steps}.')
            samples[key][seed] = mse

    alphas = sorted({alpha for alpha, _ in samples})
    budgets = sorted({parameters for _, parameters in samples})
    if not samples or any(samples[key].keys() != SEEDS for key in product(alphas, budgets)):
        raise ValueError(f'{path}: expected a complete sweep of seeds 0–9 at step {steps}.')
    percentiles = {
        budget: np.percentile([list(samples[alpha, budget].values()) for alpha in alphas],
                              [25, 50, 75], axis=1)
        for budget in budgets
    }
    return alphas, percentiles


def plot_comparison(output, results, *, subtitle, training_note, best_mse=False):
    alphas, first_model = results[0]
    budgets = sorted(first_model)
    nrows = (len(budgets) + 1) // 2
    fig = Figure(figsize=(10.8, 1.9 * nrows + 3.5), facecolor='white')
    axes = fig.subplots(nrows, 2, sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=.105, right=.974, top=.906, bottom=.148, hspace=.34, wspace=.11)
    fig.text(.105, .964, '1D Fourier fits at equal parameter budgets',
             fontsize=20, weight='bold', color='#172b45')
    fig.text(.105, .939, subtitle, fontsize=11, color='#536578')

    handles = {}
    for ax, budget in zip(axes.flat, budgets):
        ax.set_title(f'1D  ·  {budget} trainable parameters', loc='left',
                     fontsize=9.5, weight='bold', pad=7, color='#172b45')
        ax.set_yscale('log')
        ax.set_axisbelow(True)
        for (model, label, _, _, colour, linestyle, marker), (_, percentiles) in zip(MODELS, results):
            if budget not in percentiles:
                continue
            lower, median, upper = percentiles[budget]
            ax.vlines(alphas, lower, upper, color=colour, alpha=.28, linewidth=.95)
            filled_marker = model == 'relu'
            line, = ax.plot(alphas, median, color=colour, linestyle=linestyle, marker=marker,
                            linewidth=1.4, markersize=4.5 if filled_marker else 3.3,
                            markerfacecolor=colour if filled_marker else 'white', markeredgewidth=.8)
            handles[label] = line
        ax.grid(True, which='major', axis='y', color='#d7dfe6', linewidth=.65)
        ax.tick_params(labelsize=8.5, color='#9baab8')
        ax.tick_params(which='minor', axis='y', left=False)
        for spine in ax.spines.values():
            spine.set_color('#ccd5de')
    for ax in list(axes.flat)[len(budgets):]:
        ax.set_visible(False)

    ticks = (1, 1.5, 2, 2.5, 3, 3.5, 4)
    axes[0, 0].set_xticks(ticks, labels=[f'{tick:g}' for tick in ticks])
    axes[0, 0].xaxis.set_minor_locator(FixedLocator(alphas))
    axes[0, 0].yaxis.set_major_locator(LogLocator(base=10))
    error_label = 'Best in-sample MSE' if best_mse else 'In-sample MSE'
    fig.text(.039, .527, f'{error_label} (log scale)', rotation=90, va='center', fontsize=11)
    fig.text(.54, .113, 'Fourier decay exponent α  ·  larger values give smoother targets',
             ha='center', fontsize=10.5)
    labels = [label for _, label, *_ in MODELS if label in handles]
    fig.legend([handles[label] for label in labels], labels, loc='center', bbox_to_anchor=(.54, .079),
               ncol=len(labels), frameon=False, fontsize=9, columnspacing=1.45)
    caption = (
        f'Markers show the median {error_label.lower()}. '
        'Faint bars span the 25th–75th percentiles across 10 matched seeds.\n'
        f'{training_note}\n'
        'The two-edge PhyKAN appears at budgets that allow the filters to be split equally between both edges.'
    )
    fig.text(.105, .023, caption, fontsize=8.4, color='#536578', linespacing=1.45)
    fig.savefig(output, dpi=200)


def validate_grid(results):
    alphas, percentiles = results[0]
    budgets = set(percentiles)
    for (model, label, *_), (model_alphas, model_percentiles) in zip(MODELS, results):
        expected_budgets = budgets
        if model == 'kan_hidden':
            expected_budgets = {budget for budget in budgets if budget % 6 == 0}
        if model_alphas != alphas or model_percentiles.keys() != expected_budgets:
            raise ValueError(f'{label} has unexpected Fourier decay values or parameter counts.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, default=REVIEW_RESPONSES_ROOT)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--steps', type=int, default=8000)
    args = parser.parse_args()

    results = [load_checkpoint(result_directory(args.source_dir, directory) / 'runs.csv', size_column, args.steps)
               for _, _, directory, size_column, *_ in MODELS]
    validate_grid(results)

    output = args.output_dir or result_directory(args.source_dir, 'Fourier_1D_adam_comparison')
    output.mkdir(parents=True, exist_ok=True)
    figure_path = output / f'fit_mse_{args.steps}_steps.png'
    subtitle = f'Clean 1D Fourier targets · {args.steps:,} full-batch Adam steps'
    training_note = (f'Each fit used {N_POINTS:,} training points from a unit-variance 100-harmonic target '
                     f'and Adam at {LEARNING_RATE:g}.')
    plot_comparison(figure_path, results, subtitle=subtitle, training_note=training_note)
    print(f'Saved {figure_path}')
