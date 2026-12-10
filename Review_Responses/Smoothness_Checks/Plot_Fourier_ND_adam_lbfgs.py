#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plot clean ND Fourier architecture comparisons from the saved hybrid fits."""

import argparse
from collections import defaultdict
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import median

import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, LogLocator

from Fourier_MLP_lbfgs_sweep import Fit, load_manifest, read_results
from Fourier_ND_adam_lbfgs_sweep import (ALPHAS, OUTPUTS, SEEDS, SINGLE_HIDDEN_MODELS,
                                       STUDIES, read_saved_cases)
from Fourier_ND_benchmark import BUDGETS
from Fourier_result_paths import MLP_ADAM_LBFGS_RESULTS, REVIEW_RESPONSES_ROOT, result_directory


BRANCHES = {
    'Direct PhyKAN · 1-hidden-layer MLPs': ('kan_shallow', 'sigmoid', 'silu', 'relu'),
    'One-hidden-node PhyKAN · 2-hidden-layer MLPs': ('kan_hidden', 'sigmoid_2', 'silu_2', 'relu_2'),
}
RELU_ALPHAS = (1, 2, 4)
SERIES = {
    'kan': ('PhyKAN', '#172b45', '-', 'o'),
    'sigmoid': ('Sigmoid', '#107f79', '-', 's'),
    'silu': ('SiLU', '#a0592d', '-', '^'),
    'relu': ('ReLU', '#895792', 'none', 'D'),
}


def read_complete_runs(path, cases):
    completed = read_saved_cases(path, cases)
    if len(completed) != len(cases):
        raise ValueError(f'Expected all {len(cases)} fits in {path}.')
    return completed


def read_study_scores(path, cases):
    scores = defaultdict(dict)
    for case, row in read_complete_runs(path, cases).items():
        key = case.fit.dimensions, case.budget, case.model, case.fit.alpha
        error = float(row['best_mse'])
        if error <= 0:
            raise ValueError(f'Expected positive MSE on a log scale for {key}.')
        scores[key][case.fit.seed] = error
    if any(values.keys() != set(SEEDS) for values in scores.values()):
        raise ValueError('Expected the same three seeds in every depth setting.')
    return scores


def read_relu_scores(root):
    folder = result_directory(root, MLP_ADAM_LBFGS_RESULTS)
    completed = read_results(folder / 'runs.csv', load_manifest(root))
    scores = defaultdict(dict)
    for dimensions, budgets in BUDGETS.items():
        for budget, model, alpha, seed in product(budgets, ('relu', 'relu_2'), RELU_ALPHAS, SEEDS):
            fit = Fit(dimensions, budget, model, alpha, seed)
            error = float(completed[fit]['best_mse'])
            if not isfinite(error) or error <= 0:
                raise ValueError(f'Expected positive, finite ReLU MSE for {fit}.')
            scores[dimensions, budget, model, alpha][seed] = error
    return scores


def plot_depth(scores, destination):
    fig = Figure(figsize=(16.8, 10.5), facecolor='white')
    grid = fig.add_gridspec(len(BUDGETS), 5, width_ratios=(1, 1, .12, 1, 1),
                           left=.067, right=.981, bottom=.184, top=.837, hspace=.33, wspace=.12)
    fig.text(.067, .954, 'Fourier fit error across model depths',
             fontsize=20, weight='bold', color='#172b45')
    fig.text(.067, .926, 'Clean 2D–5D targets · Adam warm-up followed by L-BFGS',
             fontsize=11, color='#536578')
    axes = []
    for (heading, models), first_column in zip(BRANCHES.items(), (0, 3)):
        left = grid[0, first_column].get_position(fig).x0
        right = grid[0, first_column + 1].get_position(fig).x1
        fig.text((left + right) / 2, .877, heading, ha='center',
                 fontsize=12, weight='bold', color='#172b45')
        for i, (dimensions, budgets) in enumerate(BUDGETS.items()):
            for j, budget in enumerate(budgets):
                ax = fig.add_subplot(grid[i, first_column + j], sharey=axes[0] if axes else None)
                axes.append(ax)
                plot_panel(ax, scores, dimensions, budget, models,
                           title=f'{dimensions}D  ·  {budget} nominal parameters',
                           relu_alphas=RELU_ALPHAS,
                           show_y=first_column + j == 0, show_x=i == len(BUDGETS) - 1)

    errors = [error for seeds in scores.values() for error in seeds.values()]
    axes[0].set_ylim(min(errors) * .68, max(errors) * 1.55)
    fig.text(.025, .515, 'Best in-sample MSE (log scale)', rotation=90, va='center', fontsize=11)
    fig.text(.524, .134, 'Fourier decay exponent α  ·  larger values give smoother targets',
             ha='center', fontsize=10.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='center', bbox_to_anchor=(.524, .095), ncol=4,
               frameon=False, fontsize=10, columnspacing=2.4)
    caption = (
        'Markers show the median best training MSE. Faint bars span the full range across three paired seeds. ReLU diamonds appear at its archived α values (1, 2 and 4).\n'
        'Each fit used 1,280 Sobol points from a synthetic additive target with 100 harmonics, zero label noise and 500 Adam steps at 0.01 before L-BFGS.\n'
        'Actual parameter counts differ from nominal by at most six. Within each branch, the three MLP activations have identical trainable parameter counts.'
    )
    fig.text(.067, .028, caption, fontsize=8.5, color='#536578', linespacing=1.45)
    fig.savefig(destination, dpi=200)


def plot_single_hidden(scores, cases, destination):
    widths = {(case.fit.dimensions, case.budget, case.model): case.settings[3]
              for case in cases if case.fit.alpha == ALPHAS[0] and case.fit.seed == SEEDS[0]}
    fig = Figure(figsize=(10.8, 11.2), facecolor='white')
    grid = fig.add_gridspec(len(BUDGETS), 2, left=.105, right=.973, bottom=.185, top=.878,
                           hspace=.32, wspace=.11)
    fig.text(.105, .956, 'One hidden layer, equal parameter budgets',
             fontsize=20, weight='bold', color='#172b45')
    fig.text(.105, .926, 'Clean 2D–5D Fourier targets · Adam warm-up followed by L-BFGS',
             fontsize=11, color='#536578')
    axes = []
    for i, (dimensions, budgets) in enumerate(BUDGETS.items()):
        for j, budget in enumerate(budgets):
            ax = fig.add_subplot(grid[i, j], sharey=axes[0] if axes else None)
            axes.append(ax)
            plot_panel(ax, scores, dimensions, budget, SINGLE_HIDDEN_MODELS,
                       title=f'{dimensions}D  ·  {budget} trainable parameters', relu_alphas=ALPHAS,
                       show_y=j == 0, show_x=i == len(BUDGETS) - 1)
            kan_width = widths[dimensions, budget, 'kan_hidden_wide']
            mlp_width = widths[dimensions, budget, 'sigmoid']
            ax.set_title(f'{kan_width} KAN nodes / {mlp_width} MLP units', loc='right',
                         fontsize=8.5, color='#536578', pad=7)

    errors = [error for seeds in scores.values() for error in seeds.values()]
    axes[0].set_ylim(min(errors) * .68, max(errors) * 1.55)
    fig.text(.039, .54, 'Best in-sample MSE (log scale)', rotation=90, va='center', fontsize=11)
    fig.text(.539, .141, 'Fourier decay exponent α  ·  larger values give smoother targets',
             ha='center', fontsize=10.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='center', bbox_to_anchor=(.539, .099), ncol=4,
               frameon=False, fontsize=10, columnspacing=2.0)
    caption = (
        'Markers show the median best training MSE. Faint bars span the full range across three paired seeds.\n'
        'Each fit used 1,280 Sobol points from a synthetic additive target with 100 harmonics, zero label noise and\n'
        '500 Adam steps at 0.01 before L-BFGS. All models in a panel have the stated trainable parameter count.'
    )
    fig.text(.105, .030, caption, fontsize=8.4, color='#536578', linespacing=1.45)
    fig.savefig(destination, dpi=200)


def plot_panel(ax, scores, dimensions, budget, models, *, title, relu_alphas, show_y, show_x):
    ax.set_yscale('log')
    ax.set_axisbelow(True)
    for model in models:
        family = model.split('_')[0]
        label, colour, linestyle, marker = SERIES[family]
        alphas = relu_alphas if family == 'relu' else ALPHAS
        if family == 'relu' and relu_alphas == ALPHAS:
            linestyle = '-'
        samples = [scores[dimensions, budget, model, alpha].values() for alpha in alphas]
        ax.vlines(alphas, [min(values) for values in samples],
                  [max(values) for values in samples], color=colour, alpha=.28, linewidth=.95)
        ax.plot(alphas, [median(values) for values in samples], label=label,
                color=colour, linestyle=linestyle, linewidth=1.4, marker=marker,
                markersize=4.5 if family == 'relu' else 3.3,
                markerfacecolor=colour if family == 'relu' else 'white', markeredgewidth=.8)
    ax.set_title(title, loc='left', fontsize=9.5, weight='semibold', pad=7, color='#172b45')
    ax.set_xlim(.95, 4.06)
    ax.yaxis.set_major_locator(LogLocator(base=10))
    ax.set_xticks((1, 1.5, 2, 2.5, 3, 3.5, 4),
                  labels=('1', '1.5', '2', '2.5', '3', '3.5', '4'))
    ax.xaxis.set_minor_locator(FixedLocator(ALPHAS))
    ax.grid(True, which='major', axis='y', color='#d7dfe6', linewidth=.65)
    ax.tick_params(labelsize=8.5, labelleft=show_y, labelbottom=show_x, color='#9baab8')
    ax.tick_params(which='minor', axis='y', left=False)
    for spine in ax.spines.values():
        spine.set_color('#ccd5de')


def five_dimensional_layout_medians(completed):
    samples = defaultdict(list)
    for case, row in completed.items():
        fit = case.fit
        samples[fit.hidden_nodes, *fit.filters, fit.alpha].append(float(row['best_mse']))

    layouts = sorted({key[:3] for key in samples})
    medians = np.array([[median(samples[*layout, alpha]) for alpha in ALPHAS]
                        for layout in layouts])
    if not np.isfinite(medians).all() or np.any(medians <= 0):
        raise ValueError('Expected positive, finite median MSE for all layouts.')
    return layouts, medians


def plot_five_dimensional_layouts(completed, destination):
    layouts, medians = five_dimensional_layout_medians(completed)
    ratios = medians / medians.min(axis=0)

    fig = Figure(figsize=(10.4, 9), facecolor='white')
    grid = fig.add_gridspec(1, 2, left=.163, right=.927, top=.847, bottom=.190,
                           width_ratios=(1, .028), wspace=.07)
    ax = fig.add_subplot(grid[0, 0])
    color_axis = fig.add_subplot(grid[0, 1])
    fig.text(.105, .949, '5D PhyKAN layouts at 210 parameters',
             fontsize=20, weight='bold', color='#172b45')
    fig.text(.105, .910, '5 inputs · N hidden nodes · 1 output',
             fontsize=11, color='#536578')
    heatmap = ax.imshow(ratios, aspect='auto', cmap='YlGnBu',
                        norm=LogNorm(vmin=1, vmax=max(2, ratios.max())),
                        interpolation='nearest')
    scale = fig.colorbar(heatmap, cax=color_axis)
    scale.set_label('Median best MSE / lowest at this α', fontsize=10, labelpad=10)
    scale.ax.tick_params(labelsize=9)
    scale.outline.set_edgecolor('#ccd5de')
    ax.set_xticks(range(len(ALPHAS)), [f'{alpha:g}' for alpha in ALPHAS], fontsize=9)
    ax.set_yticks(range(len(layouts)), [f'{width:>2}    {fin:>2} / {fout:<2}'
                                     for width, fin, fout in layouts],
                  fontsize=9, fontfamily='monospace')
    ax.tick_params(length=0, pad=7)
    ax.set_xlabel('Fourier decay exponent α', fontsize=10.5, labelpad=10)
    fig.text(.163, .864, 'Rows show N and input / output filters per edge',
             ha='left', fontsize=9.5, color='#536578')
    for row, (current, previous) in enumerate(zip(layouts[1:], layouts[:-1]), start=1):
        if current[0] != previous[0]:
            ax.axhline(row - .5, color='white', linewidth=1.5)
    for row, column in zip(*np.where(ratios == 1)):
        ax.add_patch(Rectangle((column - .45, row - .40), .9, .8,
                               fill=False, edgecolor='#172b45', linewidth=1.25))
        ax.text(column, row, f'{medians[row, column]:.2g}', ha='center', va='center',
                fontsize=7.4, color='#172b45')
    for spine in ax.spines.values():
        spine.set_color('#ccd5de')

    caption = (
        'Each cell is the median best in-sample MSE across three paired seeds, divided by the smallest median\n'
        'at that α. Outlined cells show the absolute winning MSE. The colour scale is logarithmic. Fits used 1,280\n'
        'Sobol points, 100 Fourier harmonics, zero label noise and 500 Adam steps at 0.01 before L-BFGS.\n'
        'All models are bias-free. The filter count is uniform within each layer.'
    )
    fig.text(.105, .043, caption, fontsize=8.5, color='#536578', linespacing=1.4)
    fig.savefig(destination, dpi=200)


def plot_best_layouts_by_width(completed, destination):
    layouts, medians = five_dimensional_layout_medians(completed)
    widths = sorted({width for width, _, _ in layouts})
    markers = ('o', 's', '^', 'D', 'P')
    colours = ('#172b45', '#107f79', '#a0592d', '#895792', '#6b7788')
    columns = np.arange(len(ALPHAS))

    fig = Figure(figsize=(10.6, 6.7), facecolor='white')
    ax = fig.add_axes((.113, .257, .852, .547))
    fig.text(.113, .941, 'One hidden node fits best at every tested α',
             fontsize=20, weight='bold', color='#172b45')
    fig.text(.113, .889, '5D Fourier targets · 210 trainable parameters per layout',
             fontsize=11, color='#536578')
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#d7dfe6', linewidth=.7)
    for width, marker, colour in zip(widths, markers, colours, strict=True):
        indices = [i for i, layout in enumerate(layouts) if layout[0] == width]
        values = medians[indices].min(axis=0)
        ax.semilogy(columns, values, marker=marker, color=colour,
                    linewidth=2.2 if width == 1 else 1.5, markersize=5.5,
                    label=f'N = {width} ({len(indices)} layouts)' if len(indices) > 1
                    else f'N = {width} (1 layout)')

    ax.set_xlim(-.45, len(ALPHAS) - .55)
    ax.set_xticks(columns, [f'{alpha:g}' for alpha in ALPHAS], fontsize=9)
    ax.set_xlabel('Fourier decay exponent α', labelpad=7)
    ax.set_ylabel('Best median in-sample MSE (log scale)', labelpad=10)
    ax.tick_params(which='minor', axis='y', left=False)
    for spine in ax.spines.values():
        spine.set_color('#ccd5de')
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.02), ncol=5, fontsize=9,
              frameon=False, borderaxespad=0, columnspacing=1.25)

    winners = np.argmin(medians, axis=0)
    for column, winner in zip(columns, winners):
        _, input_filters, output_filters = layouts[winner]
        ax.text(column, -.202, f'{input_filters}/{output_filters}',
                transform=ax.get_xaxis_transform(), ha='center', va='center',
                fontsize=9, color='#172b45')
    fig.text(.113, .168, 'Winning input / output filters per edge', fontsize=8.7, color='#536578')
    caption = (
        'Each point is the lowest median best in-sample MSE across the tested layouts at its width and α. Medians use\n'
        'three paired seeds. The layout can change between points. The 12 α values are shown at equal spacing.\n'
        'All 23 layouts used bias-free PhyKANs, 1,280 Sobol points, 100 harmonics, zero label noise, and 500 Adam\n'
        'steps at learning rate 0.01 before L-BFGS. Input and output edges have separate uniform filter counts.'
    )
    fig.text(.113, .038, caption, fontsize=8.3, color='#536578', linespacing=1.45)
    fig.savefig(destination, dpi=200)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', choices=('depth', 'single_hidden', '5d_layout'), default='depth')
    parser.add_argument('--layout-view', choices=('heatmap', 'by-width'), default='heatmap',
                        help='Plot all 5D layouts as a heatmap or the best at each width as curves')
    parser.add_argument('--source-dir', type=Path, default=REVIEW_RESPONSES_ROOT)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    folder = result_directory(args.source_dir, OUTPUTS[args.study])
    if args.study == '5d_layout':
        filename = ('fit_error_by_layout.png' if args.layout_view == 'heatmap'
                    else 'best_fit_by_width.png')
    else:
        filename = 'smoothness_by_model.png'
    destination = args.output or folder / filename
    cases = list(STUDIES[args.study]())
    if args.study == '5d_layout':
        completed = read_complete_runs(folder / 'runs.csv', cases)
        if args.layout_view == 'heatmap':
            plot_five_dimensional_layouts(completed, destination)
        else:
            plot_best_layouts_by_width(completed, destination)
    else:
        scores = read_study_scores(folder / 'runs.csv', cases)
        if args.study == 'single_hidden':
            plot_single_hidden(scores, cases, destination)
        else:
            scores.update(read_relu_scores(args.source_dir))
            plot_depth(scores, destination)
    print(f'Saved {destination}')
