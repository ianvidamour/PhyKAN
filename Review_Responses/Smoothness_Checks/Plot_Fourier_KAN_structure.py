#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plot PhyKAN fit error across the matched Adam warm-up and L-BFGS sweeps."""

import argparse
from collections import defaultdict
from dataclasses import replace
from itertools import product
from pathlib import Path
from statistics import median

import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter

from Fourier_result_paths import (KAN_ADAM_LBFGS_RESULTS, KAN_LBFGS_RESULTS,
                                  REVIEW_RESPONSES_ROOT, result_directory)
from Fourier_KAN_lbfgs_sweep import load_manifest, read_completed


INK = '#22354a'
MUTED = '#536578'
WIDTH_COLORS = ('#617996', '#07837d', '#9763a3', '#b55129')
ALPHA_COLORS = ('#b55129', '#617996', '#07837d')
FILTER_MARKERS = ('o', 's', '^')


def make_figure(shape, size, title, caption, *, sharex=False, sharey=False):
    fig = Figure(figsize=size, layout='constrained')
    grid = fig.add_gridspec(shape[0] + 1, shape[1], height_ratios=[1] * shape[0] + [.16])
    axes = np.empty(shape, dtype=object)
    for row, col in np.ndindex(shape):
        axes[row, col] = fig.add_subplot(
            grid[row, col], sharex=axes[0, 0] if sharex and (row or col) else None,
            sharey=axes[0, 0] if sharey and (row or col) else None)
    fig.suptitle(title, x=.03, ha='left', fontsize=16, color=INK)
    footer = fig.add_subplot(grid[-1, :])
    footer.set_axis_off()
    footer.text(0, 0, caption, fontsize=8, color=MUTED, va='bottom')
    return fig, axes, footer


def style_axis(ax):
    ax.grid(True, which='major', color='#dfe5ec', linewidth=.7)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8, colors=MUTED)
    for spine in ax.spines.values():
        spine.set_color('#bbc6d1')


def width_handles(widths):
    return [Line2D([], [], color=color, linewidth=1.8,
                   label=f'{width:g} {"node" if width == 1 else "nodes"} per hidden layer')
            for width, color in zip(widths, WIDTH_COLORS)]


def plot_1d(root, scores):
    families = ('1d_shallow', '1d_hidden')
    fig, axes, _ = make_figure(
        (1, 2), (10.2, 5.4), '1D PhyKAN fit error across smoothness and filter count',
        'Median best in-sample MSE across 10 seeds. Both hidden-model edges have the displayed filter count.')
    values = [mse for family in families for mse in scores[family].values()]
    norm = LogNorm(vmin=min(values), vmax=max(values))
    for ax, family, title in zip(axes[0], families, ('[1, 1]', '[1, 1, 1]')):
        rows = {(fit.alpha, fit.filters[0]): mse for fit, mse in scores[family].items()}
        alphas, filters = (sorted({key[i] for key in rows}) for i in (0, 1))
        grid = [[rows[alpha, count] for count in filters] for alpha in alphas]
        heatmap = ax.imshow(grid, aspect='auto', cmap='viridis', norm=norm)
        ax.set_xticks(range(len(filters)), filters)
        ax.set_yticks(range(len(alphas)), [f'{alpha:g}' for alpha in alphas])
        ax.tick_params(labelsize=8, length=0, colors=MUTED)
        ax.set_title(title, color=INK)
        ax.set_xlabel('Filters per edge')
    axes[0, 0].set_ylabel('Fourier decay α')
    axes[0, 1].tick_params(labelleft=False)
    fig.colorbar(heatmap, ax=axes, label='Median best in-sample MSE', shrink=.86)
    fig.savefig(root / '01_1d_smoothness_and_filters.png', dpi=200)


def depth_scores(settings):
    budgets = defaultdict(set)
    for fit in settings:
        biases = sum(fit.shape[1:]) if fit.node_biases else 0
        budgets[fit.dimensions].add(fit.parameters - biases)
    tiers = {dim: sorted(counts) for dim, counts in budgets.items()}
    rows = {}
    for fit, mse in settings.items():
        biases = sum(fit.shape[1:]) if fit.node_biases else 0
        row = (fit.dimensions, fit.parameters - biases, fit.alpha, fit.node_biases, len(fit.filters) - 1)
        if row in rows:
            raise ValueError(f'Duplicate depth setting {row}.')
        rows[row] = mse
    return tiers, rows


def plot_depth(root, settings):
    tiers, rows = depth_scores(settings)
    dimensions = sorted(tiers)
    alphas = sorted({fit.alpha for fit in settings})
    depths = sorted({len(fit.filters) - 1 for fit in settings})
    fig, axes, footer = make_figure(
        (len(dimensions), 2), (10.3, 10.6), 'PhyKAN depth and node biases at two filter budgets',
        'Median best in-sample MSE across 3 seeds. Each hidden layer has one node. '
        'Node biases add one parameter per layer.', sharex=True, sharey=True)
    fig.supylabel('Median best in-sample MSE')
    for row, dim in enumerate(dimensions):
        for col, budget in enumerate(tiers[dim]):
            ax = axes[row, col]
            for alpha, color in zip(alphas, ALPHA_COLORS):
                for bias, line in ((False, '-'), (True, '--')):
                    values = [rows[dim, budget, alpha, bias, depth] for depth in depths]
                    ax.semilogy(depths, values, linestyle=line, marker='o', markersize=3.3,
                                linewidth=1.5, color=color)
            ax.set_xticks(depths)
            ax.set_title(f'{dim}D · {budget} filter parameters', color=INK, fontsize=10)
            style_axis(ax)
            ax.tick_params(labelleft=col == 0, labelbottom=row == len(dimensions) - 1)
            if row == len(dimensions) - 1:
                ax.set_xlabel('Hidden layers')
    handles = [Line2D([], [], color=color, label=f'α={alpha:g}')
               for alpha, color in zip(alphas, ALPHA_COLORS)]
    handles += [Line2D([], [], color=INK, linestyle=line, label=label)
                for line, label in (('-', 'No node biases'), ('--', 'With node biases'))]
    footer.legend(handles=handles, loc='upper left', ncol=5, frameon=False, fontsize=8, borderaxespad=0)
    fig.savefig(root / '02_depth_and_node_biases.png', dpi=200)


def width_scores(settings):
    rows = {}
    for fit, mse in settings.items():
        if len(set(fit.filters)) != 1:
            raise ValueError(f'Non-uniform filters in width sweep for {fit}.')
        key = (fit.dimensions, fit.hidden_nodes, fit.filters[0], fit.alpha)
        if key in rows:
            raise ValueError(f'Duplicate width setting {key}.')
        rows[key] = fit.parameters, mse
    dimensions, widths, filters, alphas = (sorted({key[i] for key in rows}) for i in range(4))
    if rows.keys() != set(product(dimensions, widths, filters, alphas)):
        raise ValueError('Incomplete width sweep.')
    return dimensions, widths, filters, alphas, rows


def plot_width(root, data):
    dimensions, widths, filters, alphas, rows = data
    fig, axes, footer = make_figure(
        (len(dimensions), len(alphas)), (12.2, 10.6),
        'How hidden width and filters per edge trade off',
        'Median best in-sample MSE across 3 seeds. Both hidden layers have the displayed width.', sharex=True, sharey=True)
    fig.supylabel('Median best in-sample MSE')
    for i, j in np.ndindex(axes.shape):
        dim, alpha = dimensions[i], alphas[j]
        ax = axes[i, j]
        for width, color in zip(widths, WIDTH_COLORS):
            counts, errors = zip(*(rows[dim, width, count, alpha] for count in filters))
            ax.loglog(counts, errors, linewidth=1.5, color=color)
            for count, mse, marker in zip(counts, errors, FILTER_MARKERS):
                ax.scatter(count, mse, s=19, color=color, marker=marker, zorder=3)
        ax.set_title(f'{dim}D · α={alpha:g}', color=INK, fontsize=10)
        style_axis(ax)
        ax.tick_params(labelleft=j == 0, labelbottom=i == len(dimensions) - 1)
        if i == len(dimensions) - 1:
            ax.set_xlabel('Trainable parameters')
    marks = [Line2D([], [], color=INK, marker=marker, linestyle='none',
                    label=f'{count:g} {"filter" if count == 1 else "filters"}/edge')
             for count, marker in zip(filters, FILTER_MARKERS)]
    footer.legend(handles=width_handles(widths) + marks, loc='upper left',
                  ncol=7, frameon=False, fontsize=7.5, borderaxespad=0,
                  columnspacing=1.25, handlelength=1.5)
    fig.savefig(root / '03_width_filters_and_parameter_cost.png', dpi=200)


def plot_dimension(root, data):
    dimensions, widths, filters, alphas, rows = data
    fig, axes, footer = make_figure(
        (len(filters), len(alphas)), (10.3, 7.5),
        'How fit error changes with input dimension',
        'Median best in-sample MSE across 3 seeds. Increasing input dimension also adds incoming edges '
        'and trainable parameters.', sharex=True, sharey=True)
    fig.supylabel('Median best in-sample MSE')
    for i, j in np.ndindex(axes.shape):
        count, alpha = filters[i], alphas[j]
        ax = axes[i, j]
        for width, color in zip(widths, WIDTH_COLORS):
            errors = [rows[dim, width, count, alpha][1] for dim in dimensions]
            ax.semilogy(dimensions, errors, marker='o', markersize=3, linewidth=1.5, color=color)
        ax.set_xticks(dimensions)
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.set_title(f'{count} {"filter" if count == 1 else "filters"}/edge · α={alpha:g}', color=INK, fontsize=10)
        style_axis(ax)
        ax.tick_params(labelleft=j == 0, labelbottom=i == len(filters) - 1)
        if i == len(filters) - 1:
            ax.set_xlabel('Input dimensions')
    footer.legend(handles=width_handles(widths), loc='upper left', ncol=4, frameon=False,
                  fontsize=8, borderaxespad=0)
    fig.savefig(root / '04_input_dimensionality.png', dpi=200)


def read_scores(root):
    policy = (5, 1e-9, 1e-6)
    manifest = load_manifest(root)
    cold = read_completed(result_directory(root, KAN_LBFGS_RESULTS) / 'runs.csv', manifest, policy)
    warm = read_completed(result_directory(root, KAN_ADAM_LBFGS_RESULTS) / 'runs.csv', manifest, policy,
                          warmup_steps=500, cold=cold)
    if warm.keys() != cold.keys() or warm.keys() != manifest.keys():
        raise ValueError('Expected complete matched Adam warm-up and cold-start sweeps.')
    grouped = defaultdict(lambda: defaultdict(list))
    for fit, row in warm.items():
        # Drop the seed while retaining the complete network architecture.
        setting = replace(fit, seed=0)
        grouped[row['family']][setting].append(float(row['best_mse']))
    if any(len(errors) != (10 if family.startswith('1d_') else 3)
           or not all(np.isfinite(mse) and mse > 0 for mse in errors)
           for family, fits in grouped.items() for errors in fits.values()):
        raise ValueError('Invalid MSE data or incomplete seed coverage.')
    return {family: {fit: median(errors) for fit, errors in fits.items()}
            for family, fits in grouped.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, default=REVIEW_RESPONSES_ROOT)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    scores = read_scores(args.source_dir)
    output = args.output_dir or result_directory(args.source_dir, KAN_ADAM_LBFGS_RESULTS) / 'structure_figures'
    output.mkdir(parents=True, exist_ok=True)
    plot_1d(output, scores)
    plot_depth(output, scores['nd_depth_bias'])
    width = width_scores(scores['nd_width'])
    plot_width(output, width)
    plot_dimension(output, width)
    print(f'Plotted {sum(map(len, scores.values())):,} network configurations in {output}.')
