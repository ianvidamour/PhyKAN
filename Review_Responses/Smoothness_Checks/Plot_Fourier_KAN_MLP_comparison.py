#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare Fourier PhyKAN and MLP fits under the same Adam and L-BFGS protocol."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np
from matplotlib.figure import Figure

from Fourier_KAN_lbfgs_sweep import load_manifest as load_kan, read_completed
from Fourier_MLP_lbfgs_sweep import PLATEAU, WARMUP_STEPS, load_manifest as load_mlp, read_results
from Fourier_result_paths import (KAN_ADAM_LBFGS_RESULTS, KAN_LBFGS_RESULTS,
                                  MLP_ADAM_LBFGS_RESULTS, REVIEW_RESPONSES_ROOT,
                                  result_directory)


MLPS = {'sigmoid': 'Sigmoid', 'silu': 'SiLU', 'relu': 'ReLU'}
COLORS = {'kan': '#172b45', 'sigmoid': '#107f79', 'silu': '#a0592d', 'relu': '#895792'}
ND_ALPHAS = (1, 2, 4)
ND_DEPTH_MODELS = (
    ('1 hidden layer', ('kan_hidden', 'silu', 'relu', 'sigmoid')),
    ('2 hidden layers', ('kan_hidden_2', 'silu_2', 'relu_2', 'sigmoid_2')),
    ('3 hidden layers', ('kan_hidden_3', 'silu_3', 'relu_3', 'sigmoid_3')),
)


def collect_scores(root):
    lbf_dir = result_directory(root, KAN_LBFGS_RESULTS)
    hybrid_dir = result_directory(root, KAN_ADAM_LBFGS_RESULTS)
    mlp_dir = result_directory(root, MLP_ADAM_LBFGS_RESULTS)
    policy = tuple(PLATEAU.values())
    kan_manifest = load_kan(root)
    cold = read_completed(lbf_dir / 'runs.csv', kan_manifest, policy)
    kan = read_completed(hybrid_dir / 'runs.csv', kan_manifest, policy, warmup_steps=WARMUP_STEPS, cold=cold)
    mlp_manifest = load_mlp(root)
    mlp = read_results(mlp_dir / 'runs.csv', mlp_manifest)
    if kan.keys() != kan_manifest.keys() or mlp.keys() != mlp_manifest.keys():
        raise ValueError('Expected complete matched PhyKAN and MLP sweeps.')

    settings = defaultdict(dict)
    for fit, row in mlp.items():
        key = (fit.dimensions, fit.budget, fit.alpha, fit.model, fit.parameters)
        settings[key][fit.seed] = (float(row['best_mse']), float(row['adam_best_mse']))
    for fit, row in kan.items():
        if row['family'] == 'nd_width':
            # This sweep had no MLP controls at the same architecture budgets.
            continue
        depth = len(fit.filters) - 1
        model = ('kan_shallow' if depth == 0 else 'kan_hidden'
                 if depth == 1 else f'kan_hidden_{depth}')
        biases = sum(fit.shape[1:]) if fit.node_biases else 0
        if biases:
            model += '_bias'
        key = (fit.dimensions, fit.parameters - biases, fit.alpha, model, fit.parameters)
        if fit.seed in settings[key]:
            raise ValueError(f'Duplicate PhyKAN comparison setting {key}, seed {fit.seed}.')
        settings[key][fit.seed] = (float(row['best_mse']), float(row['adam_best_mse']))

    by_case = {}
    for (dim, budget, alpha, model, size), samples in settings.items():
        seeds = set(range(10 if dim == 1 else 3))
        if samples.keys() != seeds or not all(np.isfinite(value) and value > 0
                                              for values in samples.values() for value in values):
            raise ValueError(f'Invalid paired results for {(dim, budget, alpha, model)}.')
        if abs(size - budget) > (0 if dim == 1 else 6):
            raise ValueError(f'Unexpected parameter budget for {model} in {dim}D.')
        best, adam = zip(*samples.values())
        lower, upper = min(best), max(best)
        by_case[dim, budget, alpha, model] = (size, len(seeds), median(best), mean(best),
                                               median(adam), mean(adam), lower, upper)
    return by_case


def write_summary(output, scores):
    with (output / 'comparison.csv').open('w', newline='') as stream:
        rows = csv.writer(stream)
        rows.writerow(('dimensions', 'nominal_parameters', 'alpha', 'model', 'trainable_parameters',
                       'n_seeds', 'hybrid_best_mse_median', 'hybrid_best_mse_mean',
                       'adam_best_mse_median', 'adam_best_mse_mean'))
        for key, values in sorted(scores.items()):
            rows.writerow((*key, *values[:6]))


def plot_1d(output, scores, *, noisy=False):
    models = {'kan_hidden': '[1,1,1] PhyKAN', **MLPS}
    series = {model: {} for model in models}
    for (dim, _, alpha, model), row in scores.items():
        if dim == 1 and model in series:
            series[model][row[0], alpha] = row
    shared_settings = set.intersection(*(set(points) for points in series.values()))
    if not shared_settings:
        raise ValueError('No parameter count and Fourier decay setting is shared by all 1D models.')
    alphas_by_budget = defaultdict(list)
    for budget, alpha in sorted(shared_settings):
        alphas_by_budget[budget].append(alpha)

    nrows = (len(alphas_by_budget) + 1) // 2
    fig = Figure(figsize=(11, 1.8 * nrows + 2.3), layout='constrained')
    axes = fig.subplots(nrows, 2, sharex=True, sharey=True, squeeze=False)
    title = ('1D clean-test error for one-hidden-layer models trained on noisy targets' if noisy
             else '1D Fourier fits for one-hidden-layer models')
    fig.suptitle(title, fontsize=16)
    uncertainty_note = '' if noisy else '\nFaint bars show the full range across 10 seeds.'
    fig.supxlabel('Fourier decay α  ·  larger values give smoother targets' + uncertainty_note)
    fig.supylabel('Median clean-test MSE' if noisy else 'Median best in-sample MSE')
    for ax, (budget, alphas) in zip(axes.flat, alphas_by_budget.items()):
        for model, label in models.items():
            rows = [series[model][budget, alpha] for alpha in alphas]
            color = COLORS[model.split('_')[0]]
            ax.plot(alphas, [row[2] for row in rows], color=color, marker='o', linewidth=1.5,
                    markersize=4, label=label)
            if not noisy:
                ax.vlines(alphas, [row[6] for row in rows], [row[7] for row in rows],
                          color=color, alpha=.25, linewidth=.8)
        ax.set_title(f'{budget} trainable parameters', fontsize=10)
        ax.set_yscale('log')
        ax.grid(True, which='major', axis='y', alpha=.2)
        ax.tick_params(labelsize=8)
    for ax in list(axes.flat)[len(alphas_by_budget):]:
        ax.set_visible(False)
    if len(alphas_by_budget) > 1 and len(alphas_by_budget) % 2:
        axes[-2, -1].tick_params(labelbottom=True)
    axes[0, 0].legend(loc='best', frameon=False, fontsize=8, ncol=2)
    fig.savefig(output / '1d_comparison.png', dpi=200)


def plot_nd(output, scores, *, noisy=False, destination=None, adam_steps=None, seed_ranges=None):
    dimensions = sorted({dim for dim, *_ in scores if dim > 1})
    fig = Figure(figsize=(15.5, 11), layout='constrained')
    grid = fig.add_gridspec(len(dimensions) + 1, 6, height_ratios=[1] * len(dimensions) + [.23])
    if adam_steps is not None:
        title = f'Multidimensional Fourier fits after {adam_steps:,} Adam steps'
        error_label = 'Median in-sample MSE'
    elif noisy:
        title = 'Multidimensional clean-test error after training on noisy targets'
        error_label = 'Median clean-test MSE'
    else:
        title = 'Multidimensional fits by activation and smoothness'
        error_label = 'Median best in-sample MSE'
    fig.suptitle(title, fontsize=16)
    fig.supylabel(error_label)
    if seed_ranges is None:
        seed_ranges = {key: row[6:8] for key, row in scores.items() if len(row) > 6}
    alphas = ND_ALPHAS
    axes = []
    for i, dim in enumerate(dimensions):
        budgets = sorted({budget for d, budget, *_ in scores if d == dim})
        for j, budget in enumerate(budgets):
            for depth_index, (depth_label, models) in enumerate(ND_DEPTH_MODELS):
                ax = fig.add_subplot(grid[i, depth_index * 2 + j], sharey=axes[0] if axes else None)
                axes.append(ax)
                for model in models:
                    family = model.split('_')[0]
                    color = COLORS[family]
                    keys = [(dim, budget, alpha, model) for alpha in alphas]
                    values = [scores[key][2] for key in keys]
                    if seed_ranges:
                        lower, upper = zip(*(seed_ranges[key] for key in keys))
                        ax.vlines(alphas, lower, upper,
                                  color=color, alpha=.25, linewidth=.8)
                    label = 'PhyKAN' if family == 'kan' else MLPS[family]
                    ax.semilogy(alphas, values, marker='o', markersize=3.5,
                                color=color, linewidth=1.4, label=label)
                ax.set_xticks(alphas)
                actual = sorted({scores[dim, budget, alpha, model][0]
                                 for alpha in alphas for model in models})
                actual_label = str(actual[0]) if len(actual) == 1 else f'{actual[0]}–{actual[-1]}'
                ax.set_title(f'{dim}D · {budget} nominal\n{depth_label} · {actual_label} actual',
                             fontsize=8)
                ax.grid(True, alpha=.2)
                ax.tick_params(labelleft=j == 0 and depth_index == 0,
                               labelbottom=i == len(dimensions) - 1)
                if i == len(dimensions) - 1:
                    ax.set_xlabel('Fourier decay α')
    footer = fig.add_subplot(grid[-1, :])
    footer.set_axis_off()
    footer.legend(*axes[0].get_legend_handles_labels(), loc='upper left', ncol=4,
                  frameon=False, fontsize=9, borderaxespad=0)
    uncertainty_note = ' Bars span the full range across three seeds.' if seed_ranges else ''
    footer.text(0, .06, 'Each panel compares architectures with the same hidden layer count. '
                'PhyKAN curves use bias-free models. Titles show actual parameter counts.' + uncertainty_note,
                fontsize=8, color='#536578')
    fig.savefig(destination or output / 'multidimensional_comparison.png', dpi=200)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, default=REVIEW_RESPONSES_ROOT)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    scores = collect_scores(args.source_dir)
    output = args.output_dir or result_directory(args.source_dir, MLP_ADAM_LBFGS_RESULTS)
    output.mkdir(parents=True, exist_ok=True)
    write_summary(output, scores)
    plot_1d(output, scores)
    plot_nd(output, scores)
    print(f'Compared {len(scores):,} configurations across 1D–5D.')
