#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Vary hidden width and filters per edge in a two-hidden-layer PhyKAN."""

import argparse
import csv
from contextlib import closing
from itertools import product
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure

from Fourier_1D_KAN_test import fit_at_steps, fit_missing, make_edge
from Fourier_ND_benchmark import BUDGETS, DESIGN_FIELDS, DESIGN_SEED, N_HARMONICS, N_POINTS, fourier_data
from Fourier_result_paths import REVIEW_RESPONSES_ROOT, result_directory


SETTING_FIELDS = ('dimensions', 'hidden_nodes', 'filters_per_edge', 'alpha')
SIZE_FIELDS = ('edges', 'trainable_parameters')
RUN_FIELDS = (*SETTING_FIELDS, 'seed', 'steps', *SIZE_FIELDS, *DESIGN_FIELDS, 'fit_mse')


def model_size(dimensions, hidden_nodes, filters_per_edge):
    edges = dimensions * hidden_nodes + hidden_nodes**2 + hidden_nodes
    return edges, 3 * filters_per_edge * edges


def make_model(dimensions, hidden_nodes, filters_per_edge, seed, lr):
    folder = Path(__file__).resolve().parent
    low_pass = np.load(folder / 'LowFilterVals.npy')
    high_pass = np.load(folder / 'HighFilterVals.npy')
    network = make_edge(filters_per_edge, seed, low_pass, high_pass, lr, layers=3,
                        dimensions=dimensions, hidden_units=hidden_nodes)
    parameters = sum(param.numel() for param in network.parameters() if param.requires_grad)
    if parameters != model_size(dimensions, hidden_nodes, filters_per_edge)[1]:
        raise ValueError(f'Unexpected parameter count for {network.KANshape}: {parameters}')
    return network


def fit_run(job):
    dimensions, hidden_nodes, filters_per_edge, alpha, seed, lr, checkpoints = job
    Xin, Yin = fourier_data(dimensions, alpha, seed)
    network = make_model(dimensions, hidden_nodes, filters_per_edge, seed, lr)
    scores = {}
    for step, _, mse in fit_at_steps(network, Xin, Yin, checkpoints):
        key = (dimensions, hidden_nodes, filters_per_edge, alpha, seed, step)
        if not np.isfinite(mse):
            raise RuntimeError(f'Non-finite MSE for {key}')
        scores[key] = mse
    return scores


def read_runs(path, expected, design):
    scores = {}
    with path.open(newline='') as stream:
        rows = csv.DictReader(stream)
        if tuple(rows.fieldnames or ()) != RUN_FIELDS:
            raise ValueError(f'Unexpected CSV columns in {path}')
        for row in rows:
            key = (int(row['dimensions']), int(row['hidden_nodes']), int(row['filters_per_edge']),
                   float(row['alpha']), int(row['seed']), int(row['steps']))
            settings = (float(row['learning_rate']), int(row['n_points']),
                        int(row['n_harmonics']), int(row['sobol_seed']))
            size = tuple(int(row[field]) for field in SIZE_FIELDS)
            mse = float(row['fit_mse'])
            if key not in expected or settings != design or size != model_size(*key[:3]):
                raise ValueError(f'{path} contains a different sweep. Use a new --output-dir.')
            if key in scores or not np.isfinite(mse) or mse < 0:
                raise ValueError(f'Duplicate or invalid MSE for {key} in {path}')
            scores[key] = mse
    return scores


def plot_fit_mse(args, step, mean_scores):
    fig = Figure(figsize=(4.1 * len(args.alphas), 2.7 * len(args.dimensions) + 0.7),
                 layout='constrained')
    axes = fig.subplots(len(args.dimensions), len(args.alphas), sharex=True, sharey=True,
                        squeeze=False)
    fig.suptitle(f'Two-hidden-layer PhyKAN after {step:,} Adam steps')
    fig.supxlabel('Trainable parameters')
    fig.supylabel('Mean in-sample MSE')
    for i, dimensions in enumerate(args.dimensions):
        for j, alpha in enumerate(args.alphas):
            ax = axes[i, j]
            for hidden in sorted(args.hidden_nodes):
                filters = sorted(args.filters)
                counts = [model_size(dimensions, hidden, count)[1] for count in filters]
                errors = [mean_scores[dimensions, hidden, count, alpha, step] for count in filters]
                ax.loglog(counts, errors, marker='o', markersize=4, label=str(hidden))
            ax.set_title(f'{dimensions}D · α={alpha:g}')
            ax.grid(True, alpha=0.25)
    axes[0, 0].legend(fontsize=8, title='Nodes per hidden layer', title_fontsize=8)
    fig.savefig(args.output_dir / 'fit_mse.png', dpi=150)


def run_test(args):
    steps = sorted(set(args.steps))
    settings = [(dimensions, hidden, filters, alpha)
                for alpha, hidden, filters, dimensions in product(
                    args.alphas, args.hidden_nodes, args.filters, args.dimensions)]
    fits = [(*setting, seed) for setting in settings for seed in args.seeds]
    expected = {(*fit, step) for fit in fits for step in steps}
    design = (args.lr, N_POINTS, N_HARMONICS, DESIGN_SEED)
    path = args.output_dir / 'runs.csv'
    resuming = path.exists() and path.stat().st_size > 0
    scores = read_runs(path, expected, design) if resuming else {}
    jobs = []
    for fit in fits:
        missing = [step for step in steps if (*fit, step) not in scores]
        if missing:
            jobs.append((*fit, args.lr, missing))
    print(f'Running {len(jobs)}/{len(fits)} fits with missing checkpoints.', flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with path.open('a', newline='') as run_file, closing(fit_missing(jobs, args.jobs, fit_run)) as results:
        rows = csv.writer(run_file)
        if not resuming:
            rows.writerow(RUN_FIELDS)
        run_file.flush()
        for done, new_scores in enumerate(results, start=1):
            rows.writerows([*key, *model_size(*key[:3]), *design, mse]
                           for key, mse in new_scores.items())
            run_file.flush()
            scores.update(new_scores)
            if done % 10 == 0 or done == len(jobs):
                print(f'Completed {done}/{len(jobs)} fits with missing checkpoints.', flush=True)

    means = {}
    with (args.output_dir / 'summary.csv').open('w', newline='') as summary_file:
        rows = csv.writer(summary_file)
        rows.writerow([*SETTING_FIELDS, 'steps', 'n_seeds', *SIZE_FIELDS, *DESIGN_FIELDS,
                       'fit_mse_mean', 'fit_mse_sd'])
        for setting in sorted(settings):
            for step in steps:
                errors = [scores[*setting, seed, step] for seed in args.seeds]
                mse = np.mean(errors)
                rows.writerow([*setting, step, len(errors), *model_size(*setting[:3]), *design,
                               mse, np.std(errors, ddof=1)])
                means[*setting, step] = mse
    plot_fit_mse(args, steps[-1], means)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--dimensions', type=int, nargs='+', choices=BUDGETS, default=list(BUDGETS),
                        help='Number of input coordinates')
    parser.add_argument('--hidden-nodes', type=int, nargs='+', default=[1, 2, 3, 4],
                        help='Number of nodes in each of the two hidden layers')
    parser.add_argument('--filters', type=int, nargs='+', default=[1, 2, 4],
                        help='Number of filters on each edge, shared across all layers')
    parser.add_argument('--alphas', type=float, nargs='+', default=[1, 2, 4], help='Fourier decay exponents')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2],
                        help='Seeds for the Fourier phases and model initialization')
    parser.add_argument('--steps', type=int, nargs='+', default=[1000, 2000, 4000, 8000],
                        help='Full-batch Adam checkpoints')
    parser.add_argument('--lr', type=float, default=0.01, help='Constant Adam learning rate')
    parser.add_argument('--jobs', type=int, default=1, help='Parallel CPU fitting workers')
    parser.add_argument('--output-dir', type=Path,
                        default=result_directory(REVIEW_RESPONSES_ROOT,
                                                  'Fourier_ND_KAN_width_results'),
                        help='Output directory. Resumes compatible runs.')
    args = parser.parse_args()
    if not np.isfinite(args.alphas).all() or not np.isfinite(args.lr) or args.lr <= 0:
        parser.error('--alphas must be finite and --lr must be positive')
    values = (args.dimensions, args.hidden_nodes, args.filters, args.alphas, args.seeds)
    if any(len(set(group)) != len(group) for group in values):
        parser.error('--dimensions, --hidden-nodes, --filters, --alphas and --seeds require distinct values')
    if min(args.hidden_nodes) < 1 or min(args.filters) < 1 or args.jobs < 1:
        parser.error('--hidden-nodes, --filters and --jobs must be positive')
    if len(args.seeds) < 2 or min(args.seeds) < 0 or min(args.steps) < 0:
        parser.error('Use at least two non-negative seeds and non-negative steps')
    torch.set_num_threads(1)
    run_test(args)
