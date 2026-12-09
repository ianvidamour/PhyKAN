#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare Fourier PhyKAN and MLP fits under the same Adam and L-BFGS protocol."""

import argparse
import csv
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, median

import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from Fourier_KAN_lbfgs_sweep import load_manifest as load_kan, read_completed
from Fourier_MLP_lbfgs_sweep import PLATEAU, WARMUP_STEPS, load_manifest as load_mlp, read_results
from Fourier_result_paths import (KAN_ADAM_LBFGS_RESULTS, KAN_LBFGS_RESULTS,
                                  MLP_ADAM_LBFGS_RESULTS, REVIEW_RESPONSES_ROOT,
                                  result_directory)


MLPS = {'silu': 'SiLU', 'relu': 'ReLU', 'sigmoid': 'Sigmoid'}
LABELS = {'kan_shallow': 'Shallow PhyKAN', 'kan_hidden': 'One-hidden-layer PhyKAN'}
COLORS = ('#172b45', '#107f79', '#a0592d', '#895792')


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
        by_case[dim, budget, alpha, model] = (size, len(seeds), median(best), mean(best),
                                               median(adam), mean(adam))
    return by_case


def write_summary(output, scores):
    with (output / 'comparison.csv').open('w', newline='') as stream:
        rows = csv.writer(stream)
        rows.writerow(('dimensions', 'nominal_parameters', 'alpha', 'model', 'trainable_parameters',
                       'n_seeds', 'hybrid_best_mse_median', 'hybrid_best_mse_mean',
                       'adam_best_mse_median', 'adam_best_mse_mean'))
        for key, values in sorted(scores.items()):
            rows.writerow((*key, *values))


def plot_1d(output, scores, *, noisy=False):
    fig = Figure(figsize=(12, 7.5), layout='constrained')
    axes = fig.subplots(2, 3)
    title = ('1D clean-test error after training on noisy targets' if noisy
             else '1D Fourier fits at exactly matched parameter counts')
    fig.suptitle(title, fontsize=16)
    fig.supxlabel('Trainable parameters')
    norm = TwoSlopeNorm(vmin=-2, vcenter=0, vmax=2)
    for i, kan_model in enumerate(LABELS):
        cases = [(budget, alpha) for dim, budget, alpha, model in scores
                 if dim == 1 and model == kan_model]
        budgets = sorted({budget for budget, _ in cases})
        alphas = sorted({alpha for _, alpha in cases})
        for j, (mlp_model, label) in enumerate(MLPS.items()):
            ratios = np.array([[scores[1, budget, alpha, mlp_model][2]
                                / scores[1, budget, alpha, kan_model][2] for budget in budgets]
                               for alpha in alphas])
            ax = axes[i, j]
            heatmap = ax.imshow(np.log10(ratios), cmap='RdBu_r', norm=norm, aspect='auto')
            ax.set_title(f'{label} vs {LABELS[kan_model]}', fontsize=9)
            ax.set_xticks(range(len(budgets)), labels=budgets, fontsize=8)
            ax.set_yticks(range(len(alphas)), labels=[f'{alpha:g}' for alpha in alphas], fontsize=8)
            ax.tick_params(length=0, labelleft=j == 0)
            if j == 0:
                ax.set_ylabel('Fourier decay α')
    fig.colorbar(heatmap, ax=axes, ticks=[-2, -1, 0, 1, 2], extend='both', shrink=.85,
                 format=FuncFormatter(lambda x, _: f'{10.0**x:g}×'),
                 label='MLP / PhyKAN median clean-test MSE' if noisy else 'MLP / PhyKAN median MSE')
    fig.savefig(output / '1d_comparison.png', dpi=200)


def models_at_setting(scores, dim, budget, alpha, *, full_depth):
    kan_models = [*LABELS, 'kan_hidden_2', 'kan_hidden_3'] if full_depth else list(LABELS)
    eligible = {'PhyKAN': kan_models}
    for name, label in MLPS.items():
        eligible[label] = [name, f'{name}_2', f'{name}_3'] if full_depth else [name]
    return {name: min(scores[dim, budget, alpha, model][2] for model in models)
            for name, models in eligible.items()}


def plot_nd(output, scores, *, noisy=False):
    dimensions = sorted({dim for dim, *_ in scores if dim > 1})
    fig = Figure(figsize=(10.7, 11), layout='constrained')
    grid = fig.add_gridspec(len(dimensions) + 1, 2, height_ratios=[1] * len(dimensions) + [.23])
    title = ('Multidimensional clean-test error after training on noisy targets' if noisy
             else 'Multidimensional fits by activation and smoothness')
    fig.suptitle(title, fontsize=16)
    fig.supylabel('Median clean-test MSE' if noisy else 'Median best in-sample MSE')
    alphas = (1, 2, 4)
    axes = []
    for i, dim in enumerate(dimensions):
        budgets = sorted({budget for d, budget, *_ in scores if d == dim})
        for j, budget in enumerate(budgets):
            ax = fig.add_subplot(grid[i, j], sharey=axes[0] if axes else None)
            axes.append(ax)
            cases = [models_at_setting(scores, dim, budget, a, full_depth=True) for a in alphas]
            for name, color in zip(cases[0], COLORS):
                ax.semilogy(alphas, [case[name] for case in cases], marker='o', markersize=4,
                            color=color, linewidth=1.7, label=name)
            ax.set_xticks(alphas)
            ax.set_title(f'{dim}D · {budget} nominal parameters', fontsize=10)
            ax.grid(True, alpha=.2)
            ax.tick_params(labelleft=j == 0, labelbottom=i == len(dimensions) - 1)
            if i == len(dimensions) - 1:
                ax.set_xlabel('Fourier decay α')
    footer = fig.add_subplot(grid[-1, :])
    footer.set_axis_off()
    footer.legend(*axes[0].get_legend_handles_labels(), loc='upper left', ncol=4,
                  frameon=False, fontsize=9, borderaxespad=0)
    footer.text(0, .06, 'Best tested depth per family at each setting. PhyKAN curves use bias-free models. '
                'MLPs are within six parameters of the nominal budgets.', fontsize=8, color='#536578')
    fig.savefig(output / 'multidimensional_comparison.png', dpi=200)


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
