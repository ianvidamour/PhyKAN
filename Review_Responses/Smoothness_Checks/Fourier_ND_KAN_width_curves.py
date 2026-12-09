#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Replay the largest and best-fitting PhyKANs where their width-sweep rankings differ."""

import argparse
import csv
from collections import defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure
from matplotlib.ticker import StrMethodFormatter

from Fourier_1D_KAN_test import fit_missing
from Fourier_ND_KAN_width_test import (DESIGN_FIELDS, DESIGN_SEED, N_HARMONICS, N_POINTS,
                                       RUN_FIELDS, fit_run, model_size, read_runs)
from Fourier_result_paths import REVIEW_RESPONSES_ROOT, result_directory


DESIGN_TYPES = (float, int, int, int)


def load_cases(path):
    scores = {}
    designs = set()
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            key = (int(row['dimensions']), int(row['hidden_nodes']), int(row['filters_per_edge']),
                   float(row['alpha']), int(row['seed']), int(row['steps']))
            design = tuple(convert(row[field]) for convert, field in zip(DESIGN_TYPES, DESIGN_FIELDS))
            mse = float(row['fit_mse'])
            if key in scores or not np.isfinite(mse) or mse < 0:
                raise ValueError(f'Duplicate or invalid MSE for {key} in {path}')
            scores[key] = mse
            designs.add(design)
    if len(designs) != 1:
        raise ValueError('Expected a single non-empty width sweep.')

    final_step = max(key[-1] for key in scores)
    final_scores = defaultdict(dict)
    seeds = {key[4] for key in scores}
    for (dim, hidden, filters, alpha, seed, step), mse in scores.items():
        if step == final_step:
            final_scores[dim, alpha, hidden, filters][seed] = mse

    cases = defaultdict(dict)
    for (dim, alpha, hidden, filters), errors in final_scores.items():
        if errors.keys() != seeds:
            raise ValueError('The final checkpoint must contain the same seeds for each architecture.')
        cases[dim, alpha][hidden, filters] = np.mean(list(errors.values()))

    exceptions = {}
    for (dim, alpha), errors in sorted(cases.items()):
        largest = max(errors, key=lambda shape: model_size(dim, *shape)[1])
        winner = min(errors, key=errors.get)
        if errors[winner] < errors[largest]:
            exceptions[dim, alpha] = (largest, winner)
    return exceptions, sorted(seeds), final_step, scores, designs.pop()


def plot_curves(path, cases, scores, seeds, steps, original_step):
    ncols = min(2, len(cases))
    nrows = (len(cases) + ncols - 1) // ncols
    fig = Figure(figsize=(5.5 * ncols, 3.3 * nrows + 0.6), layout='constrained')
    axes = fig.subplots(nrows, ncols, sharex=True, squeeze=False)
    fig.suptitle('PhyKAN training beyond the original width sweep')
    fig.supxlabel('Adam steps')
    fig.supylabel('In-sample MSE')
    for ax, ((dim, alpha), shapes) in zip(axes.flat, cases.items()):
        for (hidden, filters), color in zip(shapes, ('#ad3b30', '#17668b')):
            errors = np.array([[scores[dim, hidden, filters, alpha, seed, s] for s in steps]
                               for seed in seeds])
            ax.semilogy(steps, errors.T, color=color, linewidth=0.8, alpha=0.22)
            count = model_size(dim, hidden, filters)[1]
            ax.semilogy(steps, errors.mean(axis=0), color=color, linewidth=2,
                        label=f'{hidden} nodes, {filters} filters ({count} params)')
        ax.axvline(original_step, linestyle='--', color='0.35', linewidth=1,
                   label=f'Original endpoint ({original_step:,})')
        ax.set_title(f'{dim}D · α={alpha:g}')
        ax.tick_params(labelbottom=True)
        ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        ax.grid(True, alpha=0.22)
        ax.legend(fontsize=8)
    for ax in list(axes.flat)[len(cases):]:
        ax.set_visible(False)
    fig.savefig(path, dpi=180)


def run_test(args):
    cases, seeds, original_step, original, design = load_cases(args.source)
    if not cases:
        raise ValueError('No settings have a smaller winner at the original endpoint.')
    if args.steps < original_step:
        raise ValueError('--steps must reach the original endpoint.')
    if design[1:] != (N_POINTS, N_HARMONICS, DESIGN_SEED):
        raise ValueError('The source design differs from the current benchmark.')
    steps = sorted({*range(0, args.steps + 1, args.plot_every), args.steps,
                    *(key[-1] for key in original)})
    fits = [(dim, hidden, filters, alpha, seed)
            for (dim, alpha), shapes in cases.items() for hidden, filters in shapes for seed in seeds]
    expected = {(*fit, step) for fit in fits for step in steps}
    path = args.output_dir / 'runs.csv'
    resuming = path.exists() and path.stat().st_size > 0
    scores = read_runs(path, expected, design) if resuming else {}
    jobs = []
    for fit in fits:
        missing = [step for step in steps if (*fit, step) not in scores]
        if missing:
            jobs.append((*fit, design[0], missing))
    print(f'Running {len(jobs)}/{len(fits)} replays across {len(cases)} settings.', flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with path.open('a', newline='') as stream, closing(fit_missing(jobs, args.jobs, fit_run)) as results:
        writer = csv.writer(stream)
        if not resuming:
            writer.writerow(RUN_FIELDS)
        for done, new_scores in enumerate(results, start=1):
            for key in new_scores.keys() & original.keys():
                if not np.isclose(new_scores[key], original[key], rtol=1e-6, atol=0):
                    raise ValueError(f'Replay disagrees with the original checkpoint for {key}.')
            writer.writerows([*key, *model_size(*key[:3]), *design, mse]
                             for key, mse in new_scores.items())
            stream.flush()
            scores.update(new_scores)
            print(f'Finished replay {done}/{len(jobs)}.', flush=True)
    plot_curves(args.output_dir / 'learning_curves.png', cases, scores, seeds, steps, original_step)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    folder = result_directory(REVIEW_RESPONSES_ROOT, 'Fourier_ND_KAN_width_results')
    parser.add_argument('--source', type=Path, default=folder / 'runs.csv', help='Original width sweep')
    parser.add_argument('--output-dir', type=Path, default=folder / 'learning_curves',
                        help='Separate replay output directory')
    parser.add_argument('--steps', type=int, default=16000, help='Last training step')
    parser.add_argument('--plot-every', type=int, default=250, help='Steps between MSE measurements')
    parser.add_argument('--jobs', type=int, default=1, help='Parallel CPU fitting workers')
    args = parser.parse_args()
    if min(args.steps, args.plot_every, args.jobs) < 1:
        parser.error('--steps, --plot-every and --jobs must be positive')
    if (args.output_dir / 'runs.csv').resolve() == args.source.resolve():
        parser.error('Use a separate --output-dir to preserve the source CSV.')
    torch.set_num_threads(1)
    run_test(args)
