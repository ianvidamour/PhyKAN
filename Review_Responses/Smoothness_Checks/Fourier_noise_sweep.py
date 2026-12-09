#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Measure clean-test error as Fourier training-label noise increases."""

import argparse
import csv
from collections import Counter, defaultdict
from contextlib import closing
from itertools import product
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from Fourier_1D_KAN_test import fit_missing
from Fourier_noisy_comparison import (KEY_FIELDS, METRICS, NOISE_SEED, RUN_FIELDS, TEST_SEED,
                                      comparison_key, fit_run, load_fits, read_completed)
from Fourier_result_paths import NOISY_TARGET_RESULTS, REVIEW_RESPONSES_ROOT, result_directory


LEVELS = (0., .01, .025, .05, .10, .20)
ALPHAS = (1., 2., 4.)
ONE_D_BUDGETS = (12, 36, 96)
LABELS = {'kan': 'PhyKAN', 'silu': 'SiLU', 'relu': 'ReLU', 'sigmoid': 'Sigmoid'}
COLORS = ('#172b45', '#107f79', '#a0592d', '#895792')


def select_fits(baseline):
    candidates = defaultdict(list)
    for fit, baseline_mse in baseline.items():
        dim, budget, alpha, model, _ = comparison_key(fit)
        if alpha not in ALPHAS or (dim == 1 and budget not in ONE_D_BUDGETS) or model.endswith('_bias'):
            continue
        candidates[dim, budget, alpha, model].append((fit, baseline_mse))
    groups = defaultdict(dict)
    for (dim, budget, alpha, model), rows in candidates.items():
        if len(rows) != (10 if dim == 1 else 3):
            raise ValueError(f'Incomplete clean source for {model} at {(dim, budget, alpha)}.')
        groups[dim, budget, alpha, model.split('_')[0]][model] = rows
    selected = {}
    for options in groups.values():
        best = min(options, key=lambda model: (median(error for _, error in options[model]), model))
        selected.update(options[best])
    cases = {key[:3] for key in groups}
    if groups.keys() != {(*case, family) for case, family in product(cases, LABELS)}:
        raise ValueError('Expected all four model families in every noise-sweep setting.')
    return selected


def noise_fit(job):
    fit, level = job
    _, row = fit_run(fit, noise_std=level)
    return job, row


def result_row(fit, level, metrics, baseline):
    row = dict(zip(KEY_FIELDS, comparison_key(fit)))
    row.update(metrics, trainable_parameters=fit.parameters, noise_std=level,
               noise_seed=NOISE_SEED, test_seed=TEST_SEED, clean_fit_reference_mse=baseline[fit])
    return row


def read_saved(path, selected, levels):
    owners = {comparison_key(fit): fit for fit in selected}
    saved = {}
    with path.open(newline='') as stream:
        rows = csv.DictReader(stream)
        if tuple(rows.fieldnames or ()) != RUN_FIELDS:
            raise ValueError(f'Unexpected noise sweep columns in {path}.')
        for row in rows:
            key = (int(row['dimensions']), int(row['nominal_parameters']), float(row['alpha']),
                   row['model'], int(row['seed']))
            fit, level = owners[key], float(row['noise_std'])
            if ((fit, level) in saved or level not in levels
                    or int(row['trainable_parameters']) != fit.parameters
                    or float(row['clean_fit_reference_mse']) != selected[fit]
                    or int(row['noise_seed']) != NOISE_SEED or int(row['test_seed']) != TEST_SEED
                    or any(not np.isfinite(float(row[name])) or float(row[name]) < 0 for name in METRICS)):
                raise ValueError(f'Invalid completed fit in {path}: {(fit, level)}.')
            saved[fit, level] = row
    return saved


def summarize(path, results):
    grouped = defaultdict(list)
    for (fit, level), row in results.items():
        grouped[*comparison_key(fit)[:-1], fit.parameters, level].append(row)
    values = {}
    with path.open('w', newline='') as stream:
        csv_out = csv.writer(stream)
        csv_out.writerow((*KEY_FIELDS[:-1], 'trainable_parameters', 'noise_std', 'n_seeds',
                          *(f'{metric}_{stat}' for metric in METRICS for stat in ('median', 'mean'))))
        for (dim, budget, alpha, model, parameters, level), rows in sorted(grouped.items()):
            measures = [[float(row[metric]) for row in rows] for metric in METRICS]
            csv_out.writerow((dim, budget, alpha, model, parameters, level, len(rows),
                              *(stat(group) for group in measures for stat in (median, mean))))
            clean_test_mse_values = [
                float(row['clean_test_mse'])
                for row in rows
            ]
            values[dim, budget, alpha, model.split('_')[0], level] = median(
                clean_test_mse_values
            )
    return values


def noise_axes(ax, levels):
    ax.set_xticks([100 * level for level in levels], labels=[f'{100 * level:g}' for level in levels])
    ax.tick_params(labelsize=8)
    ax.grid(True, alpha=.23)


def plot_response(output, values, levels, *, one_dimensional):
    if one_dimensional:
        rows = [(1, budget) for budget in ONE_D_BUDGETS]
        title = '1D clean-test error as label noise increases'
        figure_name = '1d_noise_response.png'
    else:
        rows = [(dim, None) for dim in range(2, 6)]
        title = '2D–5D clean-test error as label noise increases'
        figure_name = 'multidimensional_noise_response.png'
    fig = Figure(figsize=(11.5, 2.7 * len(rows) + .9), layout='constrained')
    grid = fig.add_gridspec(len(rows) + 1, len(ALPHAS), height_ratios=[1] * len(rows) + [.23])
    fig.suptitle(title, fontsize=16)
    fig.supylabel('Median clean-test MSE')
    first = None
    for i, (dim, fixed_budget) in enumerate(rows):
        for j, alpha in enumerate(ALPHAS):
            ax = fig.add_subplot(grid[i, j], sharey=first)
            if first is None:
                first = ax
            budgets = ([fixed_budget] if one_dimensional else
                       sorted({budget for d, budget, *_ in values if d == dim}))
            for budget, line in zip(budgets, ('-', '--')):
                for family, color in zip(LABELS, COLORS):
                    errors = [values[dim, budget, alpha, family, level] for level in levels]
                    ax.semilogy([100 * level for level in levels], errors,
                                marker='o', markersize=3.5, color=color, linestyle=line)
            subtitle = f'{fixed_budget} parameters' if one_dimensional else f'{dim}D'
            ax.set_title(f'{subtitle} · α={alpha:g}', fontsize=10)
            noise_axes(ax, levels)
            ax.tick_params(labelleft=j == 0, labelbottom=i == len(rows) - 1)
            if i == len(rows) - 1:
                ax.set_xlabel('Noise SD (% of target SD)')
    handles = [Line2D([], [], color=color, label=label)
               for label, color in zip(LABELS.values(), COLORS)]
    if not one_dimensional:
        handles.extend(Line2D([], [], color='#333333', linestyle=line, label=label)
                       for line, label in (('-', 'Lower budget'), ('--', 'Higher budget')))
    footer = fig.add_subplot(grid[-1, :])
    footer.set_axis_off()
    footer.legend(handles=handles, ncol=len(handles), loc='upper left', frameon=False, fontsize=9)
    footer.text(0, .05, 'Architecture is fixed across noise levels within each family and setting.',
                fontsize=8, color='#526477')
    fig.savefig(output / figure_name, dpi=200)


def plot_winners(output, values, levels):
    fig = Figure(figsize=(10, 4), layout='constrained')
    axes = fig.subplots(1, 2)
    fig.suptitle('Which model family leads at each noise level?', fontsize=15)
    cases = {key[:3] for key in values}
    for ax, one_d in zip(axes, (True, False)):
        settings = sorted(case for case in cases if (case[0] == 1) == one_d)
        counts = [Counter(min(LABELS, key=lambda family: values[*case, family, level])
                          for case in settings) for level in levels]
        for family, color in zip(LABELS, COLORS):
            ax.plot([100 * level for level in levels], [row[family] for row in counts],
                    color=color, marker='o', markersize=4, label=LABELS[family])
        noise_axes(ax, levels)
        ax.set_title(f'{"1D" if one_d else "2D–5D"} · {len(settings)} settings', fontsize=10)
        ax.set_ylim(-.4, len(settings) + .4)
        ax.set_xlabel('Noise SD (% of target SD)')
    axes[0].set_ylabel('Settings with lowest median clean-test MSE')
    axes[1].legend(fontsize=8)
    fig.savefig(output / 'noise_winners.png', dpi=200)


def run_sweep(args):
    baseline, owners = load_fits(args.source_dir)
    selected = select_fits(baseline)
    source_runs = result_directory(args.source_dir, NOISY_TARGET_RESULTS) / 'runs.csv'
    previous = read_completed(source_runs, baseline, owners, .05)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / 'runs.csv'
    resuming = path.exists() and path.stat().st_size > 0
    saved = read_saved(path, selected, LEVELS) if resuming else {}
    imported = {(fit, .05): previous[fit] for fit in selected if (fit, .05) not in saved}
    saved.update(imported)
    jobs = sorted(set(product(selected, LEVELS)) - saved.keys(),
                  key=lambda job: (-job[0].parameters, comparison_key(job[0]), job[1]))
    print(f'{len(selected):,} fixed fits at {len(LEVELS)} levels. '
          f'Reusing {len(saved):,}, running {len(jobs):,}.', flush=True)
    with path.open('a', newline='') as stream, closing(fit_missing(jobs, args.jobs, noise_fit)) as results:
        writer = csv.DictWriter(stream, fieldnames=RUN_FIELDS)
        if not resuming:
            writer.writeheader()
        writer.writerows(imported.values())
        stream.flush()
        for done, ((fit, level), metrics) in enumerate(results, start=1):
            row = result_row(fit, level, metrics, selected)
            writer.writerow(row)
            stream.flush()
            saved[fit, level] = row
            if done % 50 == 0 or done == len(jobs):
                print(f'Completed {len(saved):,}/{len(selected) * len(LEVELS):,} fits.', flush=True)
    values = summarize(args.output_dir / 'summary.csv', saved)
    plot_response(args.output_dir, values, LEVELS, one_dimensional=True)
    plot_response(args.output_dir, values, LEVELS, one_dimensional=False)
    plot_winners(args.output_dir, values, LEVELS)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, default=REVIEW_RESPONSES_ROOT)
    parser.add_argument('--output-dir', type=Path,
                        default=result_directory(REVIEW_RESPONSES_ROOT, 'Fourier_noise_sweep_results'))
    parser.add_argument('--jobs', type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    source_runs = result_directory(args.source_dir, NOISY_TARGET_RESULTS) / 'runs.csv'
    if (args.output_dir / 'runs.csv').resolve() == source_runs.resolve():
        parser.error('Use an output directory separate from the original noise run.')
    torch.set_num_threads(1)
    run_sweep(args)
