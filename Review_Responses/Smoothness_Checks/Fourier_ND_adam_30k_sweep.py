#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run and plot a resumable matched-depth 2D–5D Adam capacity sweep."""

import argparse
import csv
import itertools
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure
from torch import nn

from Fourier_1D_KAN_test import fit_at_steps as fit_kan, make_edge
from Fourier_1D_MLP_test import ACTIVATIONS, fit_at_steps as fit_mlp
from Fourier_ND_benchmark import (BUDGETS, DESIGN_SEED, N_HARMONICS, N_POINTS,
                                  fourier_data, model_widths)
from Fourier_result_paths import REVIEW_RESPONSES_ROOT, result_directory

ALPHAS = (1, 2, 4)
SEEDS = (0, 1, 2)
DEPTHS = (1, 2, 3)
MODELS = ('kan', 'sigmoid', 'silu', 'relu')
STEPS = 30000
LEARNING_RATE = 0.01
OUTPUT = 'Fourier_ND_adam_30k_matched_depth_results'
FIELDS = ('dimensions', 'nominal_parameters', 'actual_parameters', 'depth', 'model',
          'hidden_widths', 'filters_per_layer', 'alpha', 'seed', 'steps', 'learning_rate',
          'n_points', 'n_harmonics', 'sobol_seed', 'fit_mse')


def budgets_for(dimensions):
    """Keep historical tiers and add five evenly spaced exact one-hidden tiers."""
    unit = math.lcm(3, dimensions + 2)
    largest = max(BUDGETS[dimensions])
    top = round(1000 / unit) * unit
    added = [round((largest + (top - largest) * i / 5) / unit) * unit for i in range(1, 6)]
    return tuple(sorted(set((*BUDGETS[dimensions], *added))))


def mlp_layout(dimensions, budget, depth):
    """Choose balanced widths nearest the nominal count, breaking ties lexically."""
    if depth == 1:
        width = round(budget / (dimensions + 2))
        actual = (dimensions + 2) * width
        return (width,), actual
    candidates = []
    scale = max(1, round((budget / (depth - 1)) ** .5))
    for base in range(1, max(scale + 3, 5)):
        for increments in itertools.product((0, 1), repeat=depth):
            widths = tuple(base + increment for increment in increments)
            sizes = (dimensions, *widths, 1)
            count = sum((left + 1) * right for left, right in zip(sizes[:-2], sizes[1:-1])) + widths[-1]
            candidates.append((abs(count - budget), max(widths) - min(widths), widths, count))
    _, _, widths, count = min(candidates)
    return widths, count


def kan_layout(dimensions, budget, depth):
    """Use one node per hidden layer and balance an exact integer filter layout."""
    remainder = budget // 3
    if budget % 3:
        raise ValueError(f'{budget} is not divisible by three')
    # KAN parameters are 3 * sum(n_in * n_out * filters_on_edge).
    coeffs = (dimensions,) + (1,) * depth
    candidates = []
    for first in range(1, remainder // dimensions + 1):
        left = remainder - dimensions * first
        if left < depth:
            continue
        base, extra = divmod(left, depth)
        rest = (base,) * (depth - extra) + (base + 1,) * extra
        counts = (first, *rest)
        candidates.append((max(counts) - min(counts), max(counts), counts))
    if not candidates:
        raise ValueError(f'No exact PhyKAN layout for {dimensions}D, {depth} hidden, {budget} params')
    _, _, counts = min(candidates)
    return (1,) * depth, counts, budget


def settings():
    for dim in BUDGETS:
        for budget, depth, model, alpha, seed in itertools.product(
                budgets_for(dim), DEPTHS, MODELS, ALPHAS, SEEDS):
            historical = budget in BUDGETS[dim]
            if historical and model == 'kan':
                layout = model_widths(dim, budget, 'kan_hidden' if depth == 1 else f'kan_hidden_{depth}')
                widths = (1,) * depth
                filters = tuple(getattr(layout, name) for name in
                                ('first_edge_filters', 'second_edge_filters',
                                 'third_edge_filters', 'fourth_edge_filters')[:depth + 1])
                actual = layout.actual_parameters
            elif model == 'kan':
                widths, filters, actual = kan_layout(dim, budget, depth)
            elif historical:
                widths = model_widths(dim, budget, f'{model}_{depth}' if depth > 1 else model)
                widths = (widths.hidden_units, widths.second_hidden_units,
                          widths.third_hidden_units)[:depth]
                widths = tuple(width for width in widths if width)
                actual = model_widths(dim, budget, f'{model}_{depth}' if depth > 1 else model).actual_parameters
                filters = ()
            else:
                widths, actual = mlp_layout(dim, budget, depth)
                filters = ()
            yield (dim, budget, actual, depth, model, widths, filters, alpha, seed)


def build_model(dim, model, widths, filters, seed):
    if model == 'kan':
        folder = Path(__file__).resolve().parent
        return make_edge(filters, seed, np.load(folder / 'LowFilterVals.npy'),
                         np.load(folder / 'HighFilterVals.npy'), LEARNING_RATE,
                         layers=len(filters), dimensions=dim)
    torch.manual_seed(seed)
    activation = ACTIVATIONS[model]
    sizes = (dim, *widths, 1)
    layers = []
    for index, (left, right) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(nn.Linear(left, right, bias=index < len(widths)))
        if index < len(widths):
            layers.append(activation())
    return nn.Sequential(*layers)


def train(setting):
    dim, budget, actual, depth, model, widths, filters, alpha, seed = setting
    inputs, targets = fourier_data(dim, alpha, seed)
    network = build_model(dim, model, widths, filters, seed)
    if sum(parameter.numel() for parameter in network.parameters()) != actual:
        raise ValueError(f'Layout count mismatch for {setting}')
    if model == 'kan':
        mse = next(fit_kan(network, inputs, targets, (STEPS,)))[2]
    else:
        mse = next(fit_mlp(network, inputs, targets, (STEPS,), LEARNING_RATE))[1]
    if not np.isfinite(mse):
        raise RuntimeError(f'Non-finite MSE for {setting}')
    return mse


def run(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / 'runs.csv'
    def serialize(row):
        return tuple(map(str, (*row[:5], '/'.join(map(str, row[5])),
                               '/'.join(map(str, row[6])), *row[7:])))

    all_settings = list(settings())
    expected = {serialize(row) for row in all_settings}
    completed = set()
    if path.exists() and path.stat().st_size:
        with path.open(newline='') as stream:
            reader = csv.DictReader(stream)
            if tuple(reader.fieldnames or ()) != FIELDS:
                raise ValueError(f'Unexpected columns in {path}')
            for row in reader:
                key = tuple(row[name] for name in ('dimensions', 'nominal_parameters', 'actual_parameters',
                                                    'depth', 'model', 'hidden_widths', 'filters_per_layer',
                                                    'alpha', 'seed'))
                if key not in expected or key in completed or int(row['steps']) != STEPS:
                    raise ValueError(f'Incompatible or duplicate row: {key}')
                completed.add(key)
    mode = 'a' if completed else 'w'
    with path.open(mode, newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        if mode == 'w':
            writer.writeheader()
        pending = [row for row in all_settings if serialize(row) not in completed][:args.limit]
        print(f'{len(expected)} fits total; {len(completed)} saved; {len(pending)} this chunk.', flush=True)
        def save_result(row, mse):
            dim, budget, actual, depth, model, widths, filters, alpha, seed = row
            writer.writerow(dict(dimensions=dim, nominal_parameters=budget, actual_parameters=actual,
                                 depth=depth, model=model, hidden_widths='/'.join(map(str, widths)),
                                 filters_per_layer='/'.join(map(str, filters)), alpha=alpha, seed=seed,
                                 steps=STEPS, learning_rate=LEARNING_RATE, n_points=N_POINTS,
                                 n_harmonics=N_HARMONICS, sobol_seed=DESIGN_SEED, fit_mse=mse))
            stream.flush()
            completed.add(serialize(row))

        if args.jobs == 1:
            results = map(lambda row: (row, train(row)), pending)
            for done, (row, mse) in enumerate(results, start=1):
                save_result(row, mse)
                if done % 10 == 0 or done == len(pending):
                    print(f'Saved {len(completed)}/{len(expected)} fits.', flush=True)
        else:
            with ProcessPoolExecutor(max_workers=args.jobs) as pool:
                for done, (row, mse) in enumerate(zip(pending, pool.map(train, pending)), start=1):
                    save_result(row, mse)
                    if done % 10 == 0 or done == len(pending):
                        print(f'Saved {len(completed)}/{len(expected)} fits.', flush=True)


def plot(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    samples = {}
    actual_counts = {}
    path = args.source_dir / 'runs.csv'
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            if int(row['steps']) == STEPS:
                key = tuple(int(row[name]) for name in ('dimensions', 'nominal_parameters', 'depth'))
                case = (key, row['model'], float(row['alpha']))
                samples.setdefault(case, {})[int(row['seed'])] = float(row['fit_mse'])
                actual_key = (*key, row['model'])
                actual = int(row['actual_parameters'])
                if actual_key in actual_counts and actual_counts[actual_key] != actual:
                    raise ValueError(f'{path}: inconsistent actual parameter count for {actual_key}')
                actual_counts[actual_key] = actual
    expected = {(dim, budget, depth, model, alpha) for dim in BUDGETS for budget in budgets_for(dim)
                for depth in DEPTHS for model in MODELS for alpha in ALPHAS}
    if set(((*key, model, alpha) for (key, model, alpha) in samples)) != expected or any(
            set(values) != set(SEEDS) for values in samples.values()):
        raise ValueError(f'{path}: incomplete 30,000-step matched sweep')
    for dim in BUDGETS:
        for depth in DEPTHS:
            budgets = budgets_for(dim)
            fig = Figure(figsize=(12, 7), layout='constrained')
            axes = fig.subplots(2, 4, sharex=True, sharey=True)
            for ax, budget in zip(axes.flat, budgets):
                for model in MODELS:
                    medians, lows, highs, counts = [], [], [], set()
                    for alpha in ALPHAS:
                        values = [samples[((dim, budget, depth), model, alpha)][seed]
                                  for seed in SEEDS]
                        medians.append(np.median(values))
                        lows.append(min(values))
                        highs.append(max(values))
                        actual_count = actual_counts[dim, budget, depth, model]
                        counts.add(actual_count)
                    actual_label = str(next(iter(counts))) if len(counts) == 1 else 'varies'
                    ax.plot(ALPHAS, medians, marker='o', linewidth=1.2,
                            label=f'{model} · {actual_label} actual')
                    ax.vlines(ALPHAS, lows, highs, alpha=.25, linewidth=.8)
                ax.set_yscale('log')
                ax.set_title(f'{budget} nominal')
                ax.set_xticks(ALPHAS)
                ax.grid(True, which='major', alpha=.2)
            for ax in axes.flat[len(budgets):]:
                ax.set_visible(False)
            axes[0, 0].set_ylabel('Median in-sample MSE')
            axes[1, 0].set_ylabel('Median in-sample MSE')
            for ax in axes[-1]:
                ax.set_xlabel('Fourier decay α')
            axes[0, 0].legend(frameon=False, fontsize=8)
            fig.suptitle(f'{dim}D · {depth} hidden layer(s) · {STEPS:,} Adam steps')
            fig.savefig(args.output_dir / f'fit_mse_{dim}d_depth{depth}_{STEPS}.png', dpi=180)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'plot'))
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--source-dir', type=Path)
    parser.add_argument('--limit', type=int, help='Maximum fits to train in this invocation')
    parser.add_argument('--jobs', type=int, default=1, help='Parallel CPU fitting workers')
    args = parser.parse_args()
    default = result_directory(REVIEW_RESPONSES_ROOT, OUTPUT)
    args.output_dir = args.output_dir or default
    args.source_dir = args.source_dir or args.output_dir
    if args.jobs < 1 or (args.limit is not None and args.limit < 1):
        parser.error('--jobs and --limit must be positive')
    torch.set_num_threads(1)
    run(args) if args.action == 'run' else plot(args)
