#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare PhyKAN and MLP approximation on additive Fourier targets at similar sizes."""

import argparse
import csv
from contextlib import closing
from itertools import product
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from torch import nn

from Fourier_1D_KAN_test import fit_at_steps as fit_kan, fit_missing, make_edge
from Fourier_1D_MLP_test import ACTIVATIONS, fit_at_steps as fit_mlp, make_mlp
from Fourier_ND import fourier_smoothness_test
from Fourier_result_paths import REVIEW_RESPONSES_ROOT, result_directory


BUDGETS = {2: (96, 192), 3: (90, 180), 4: (96, 192), 5: (105, 210)}
MODELS = {
    'kan_shallow': 'Shallow\nPhyKAN',
    'kan_hidden': 'Hidden\nPhyKAN',
    'silu': 'SiLU',
    'relu': 'ReLU',
    'sigmoid': 'Sigmoid',
}
TWO_HIDDEN_MODELS = {
    'kan_hidden_2': 'PhyKAN\n2 hidden',
    'silu_2': 'SiLU\n2 hidden',
    'relu_2': 'ReLU\n2 hidden',
    'sigmoid_2': 'Sigmoid\n2 hidden',
}
THREE_HIDDEN_MODELS = {
    'kan_hidden_3': 'PhyKAN\n3 hidden',
    'silu_3': 'SiLU\n3 hidden',
    'relu_3': 'ReLU\n3 hidden',
    'sigmoid_3': 'Sigmoid\n3 hidden',
}
KAN_LAYERS = {'kan_shallow': 1, 'kan_hidden': 2, 'kan_hidden_2': 3, 'kan_hidden_3': 4}
KAN_BIAS_MODELS = {
    'kan_shallow': '0 hidden',
    'kan_shallow_bias': '0 hidden\nwith bias',
    'kan_hidden': '1 hidden',
    'kan_hidden_bias': '1 hidden\nwith bias',
    'kan_hidden_2': '2 hidden',
    'kan_hidden_2_bias': '2 hidden\nwith bias',
}
THREE_HIDDEN_BIAS_MODELS = {'kan_hidden_3': '3 hidden', 'kan_hidden_3_bias': '3 hidden\nwith bias'}
# Both hidden layers learn biases. The widths differ by at most one unit and
# put the trainable parameter count as close to the nominal budget as possible.
MLP_LAYOUTS = {
    (2, 96): (8, 7), (2, 192): (12, 11),
    (3, 90): (7, 7), (3, 180): (11, 10),
    (4, 96): (7, 7), (4, 192): (11, 11),
    (5, 105): (7, 7), (5, 210): (11, 11),
}
THREE_HIDDEN_MLP_LAYOUTS = {
    (2, 96): (6, 5, 6), (2, 192): (8, 9, 8),
    (3, 90): (5, 5, 6), (3, 180): (8, 8, 8),
    (4, 96): (5, 5, 6), (4, 192): (8, 8, 8),
    (5, 105): (5, 6, 5), (5, 210): (8, 8, 9),
}
N_POINTS = 1280
N_HARMONICS = 100
DESIGN_SEED = 0
FIT_FIELDS = ('dimensions', 'parameters', 'alpha', 'model', 'seed', 'steps')
DESIGN_FIELDS = ('learning_rate', 'n_points', 'n_harmonics', 'sobol_seed')
WIDTH_FIELDS = ('first_edge_filters', 'second_edge_filters', 'hidden_units')
EXTENDED_WIDTH_FIELDS = (*WIDTH_FIELDS, 'third_edge_filters', 'second_hidden_units',
                         'actual_parameters')
THREE_HIDDEN_WIDTH_FIELDS = (*EXTENDED_WIDTH_FIELDS, 'fourth_edge_filters', 'third_hidden_units')


class ModelWidths(NamedTuple):
    first_edge_filters: int = 0
    second_edge_filters: int = 0
    hidden_units: int = 0
    third_edge_filters: int = 0
    second_hidden_units: int = 0
    actual_parameters: int = 0
    fourth_edge_filters: int = 0
    third_hidden_units: int = 0


def model_widths(dimensions, budget, model):
    if model.startswith('kan_'):
        layers = KAN_LAYERS[model.removesuffix('_bias')]
        total_filters = budget // 3
        first = round(total_filters / (dimensions + layers - 1))
        counts = [first]
        if layers > 1:
            per_edge, extra = divmod(total_filters - dimensions * first, layers - 1)
            counts.extend([per_edge] * (layers - 1 - extra) + [per_edge + 1] * extra)
        first, second, third, fourth = counts + [0] * (4 - layers)
        return ModelWidths(first_edge_filters=first, second_edge_filters=second,
                           third_edge_filters=third, fourth_edge_filters=fourth,
                           actual_parameters=budget + (layers if model.endswith('_bias') else 0))
    if model in THREE_HIDDEN_MODELS:
        first, second, third = THREE_HIDDEN_MLP_LAYOUTS[dimensions, budget]
    elif model in TWO_HIDDEN_MODELS:
        first, second = MLP_LAYOUTS[dimensions, budget]
        third = 0
    else:
        return ModelWidths(hidden_units=budget // (dimensions + 2), actual_parameters=budget)
    parameters = (dimensions + 1) * first + (first + 1) * second
    parameters += (second + 2) * third if third else second
    return ModelWidths(hidden_units=first, second_hidden_units=second,
                       third_hidden_units=third, actual_parameters=parameters)


def make_model(dimensions, budget, model, seed, lr):
    widths = model_widths(dimensions, budget, model)
    if widths.second_hidden_units:
        torch.manual_seed(seed)
        activation = ACTIVATIONS[model.split('_')[0]]
        layer_sizes = [dimensions, widths.hidden_units, widths.second_hidden_units]
        if widths.third_hidden_units:
            layer_sizes.append(widths.third_hidden_units)
        model_layers = []
        for input_size, output_size in zip(layer_sizes, layer_sizes[1:]):
            model_layers.extend((nn.Linear(input_size, output_size), activation()))
        output_layer = nn.Linear(layer_sizes[-1], 1, bias=False)
        return nn.Sequential(*model_layers, output_layer)
    if widths.hidden_units:
        return make_mlp(widths.hidden_units, seed, model, dimensions=dimensions)

    folder = Path(__file__).resolve().parent
    low_pass = np.load(folder / 'LowFilterVals.npy')
    high_pass = np.load(folder / 'HighFilterVals.npy')
    filter_counts = tuple(
        count
        for count in (
            widths.first_edge_filters,
            widths.second_edge_filters,
            widths.third_edge_filters,
            widths.fourth_edge_filters,
        )
        if count
    )
    return make_edge(
        filter_counts,
        seed,
        low_pass,
        high_pass,
        lr,
        layers=len(filter_counts),
        dimensions=dimensions,
        node_biases=model.endswith('_bias'),
    )


def fourier_data(dimensions, alpha, seed):
    design = torch.quasirandom.SobolEngine(max(BUDGETS), scramble=True, seed=DESIGN_SEED)
    input_points = design.draw(N_POINTS, dtype=torch.float64)[:, :dimensions]
    target_values = fourier_smoothness_test(
        input_points.numpy().T,
        N_HARMONICS,
        alpha,
        seed=seed,
    )
    return (
        input_points.to(dtype=torch.float32).contiguous(),
        torch.tensor(target_values, dtype=torch.float32).unsqueeze(1),
    )


def fit_run(job):
    dimensions, budget, alpha, model, seed, lr, checkpoints = job
    inputs, targets = fourier_data(dimensions, alpha, seed)
    network = make_model(dimensions, budget, model, seed, lr)
    actual_parameters = model_widths(dimensions, budget, model).actual_parameters
    if sum(param.numel() for param in network.parameters()) != actual_parameters:
        raise ValueError(f'Unexpected parameter count for {model} at budget {budget} in {dimensions}D')
    if model.startswith('kan_'):
        checkpoint_errors = (
            (step, fit_mse)
            for step, _, fit_mse in fit_kan(network, inputs, targets, checkpoints)
        )
    else:
        checkpoint_errors = fit_mlp(network, inputs, targets, checkpoints, lr)
    scores = {}
    for step, fit_mse in checkpoint_errors:
        key = (dimensions, budget, alpha, model, seed, step)
        if not np.isfinite(fit_mse):
            raise RuntimeError(f'Non-finite MSE for {key}')
        scores[key] = fit_mse
    return scores


def read_runs(path, expected, design, width_fields, *, importing=False):
    scores = {}
    columns = (*FIT_FIELDS, *DESIGN_FIELDS, *width_fields, 'fit_mse')
    with path.open(newline='') as run_file:
        rows = csv.DictReader(run_file)
        if importing:
            for fields in (WIDTH_FIELDS, EXTENDED_WIDTH_FIELDS, THREE_HIDDEN_WIDTH_FIELDS):
                source_columns = (*FIT_FIELDS, *DESIGN_FIELDS, *fields, 'fit_mse')
                if tuple(rows.fieldnames or ()) == source_columns:
                    width_fields, columns = fields, source_columns
                    break
        if tuple(rows.fieldnames or ()) != columns:
            raise ValueError(f'Unexpected run CSV columns in {path}')
        for row in rows:
            key = (int(row['dimensions']), int(row['parameters']), float(row['alpha']),
                   row['model'], int(row['seed']), int(row['steps']))
            settings = (float(row['learning_rate']), int(row['n_points']),
                        int(row['n_harmonics']), int(row['sobol_seed']))
            if importing and key not in expected:
                continue
            if key not in expected or settings != design:
                raise ValueError(f'{path} contains a different sweep. Use a new --output-dir.')
            widths = tuple(int(row[field]) for field in width_fields)
            fit_mse = float(row['fit_mse'])
            layout = model_widths(*key[:2], key[3])
            missing_layout = (key[3] not in MODELS if width_fields == WIDTH_FIELDS
                              else any(layout[len(width_fields):]))
            if missing_layout or widths != layout[:len(width_fields)]:
                raise ValueError(f'{path} lacks layout metadata for {key[3]}.')
            if key in scores or not np.isfinite(fit_mse) or fit_mse < 0:
                raise ValueError(f'Duplicate or invalid score for {key} in {path}')
            scores[key] = fit_mse
    return scores


def plot_fit_mse(args, step, means, models):
    panels = [(dim, budget) for dim in args.dimensions for budget in BUDGETS[dim]]
    final = {key: mse for key, mse in means.items() if key[-1] == step}
    floor = max(min(final.values()), np.finfo(float).tiny)
    norm = LogNorm(vmin=floor, vmax=max(max(final.values()), 2 * floor))
    fig = Figure(figsize=(max(10, 1.55 * len(models)),
                         2.6 * len(args.dimensions) + 0.8), layout='constrained')
    axes = fig.subplots(len(args.dimensions), 2, squeeze=False)
    fig.suptitle(f'Mean in-sample MSE after {step:,} Adam steps')
    budget_label = 'nominal parameters' if len(models) > len(MODELS) else 'trainable parameters'
    for ax, (dim, budget) in zip(axes.flat, panels):
        errors = np.array([[final[dim, budget, alpha, model, step] for model in models]
                           for alpha in args.alphas])
        heatmap = ax.imshow(np.maximum(errors, floor), aspect='auto', cmap='viridis', norm=norm)
        ax.set_title(f'{dim}D · {budget} {budget_label}')
        ax.set_xticks(range(len(models)), labels=models.values(), fontsize=7)
        ax.set_yticks(range(len(args.alphas)), labels=[f'{alpha:g}' for alpha in args.alphas])
        ax.set_ylabel('Fourier decay α')
    fig.colorbar(heatmap, ax=axes, label='Mean MSE across seeds')
    fig.savefig(args.output_dir / 'fit_mse.png', dpi=150)


def run_test(args):
    models = MODELS
    width_fields = WIDTH_FIELDS
    if args.add_second_hidden_layer or args.add_third_hidden_layer:
        models = {**MODELS, **TWO_HIDDEN_MODELS}
        width_fields = EXTENDED_WIDTH_FIELDS
    if args.kan_bias_test:
        models = KAN_BIAS_MODELS
        width_fields = EXTENDED_WIDTH_FIELDS
    if args.add_third_hidden_layer:
        extra_models = THREE_HIDDEN_BIAS_MODELS if args.kan_bias_test else THREE_HIDDEN_MODELS
        models = {**models, **extra_models}
        width_fields = THREE_HIDDEN_WIDTH_FIELDS
    steps = sorted(set(args.steps))
    settings = [
        (dimension, BUDGETS[dimension][budget_tier], alpha, model)
        for budget_tier, alpha, dimension, model
        in product(range(2), args.alphas, args.dimensions, models)
    ]
    fit_settings = [
        (*setting, seed)
        for setting in settings
        for seed in args.seeds
    ]
    expected = {
        (*fit_setting, step)
        for fit_setting in fit_settings
        for step in steps
    }
    design = (args.lr, N_POINTS, N_HARMONICS, DESIGN_SEED)
    path = args.output_dir / 'runs.csv'
    if any(source.resolve() == path.resolve() for source in args.reuse_runs):
        raise ValueError('Use a different --output-dir to preserve the baseline CSV.')
    resuming = path.exists() and path.stat().st_size > 0
    scores = read_runs(path, expected, design, width_fields) if resuming else {}
    imported = {}
    for source_path in args.reuse_runs:
        source = read_runs(source_path, expected, design, width_fields, importing=True)
        if any(scores[key] != source[key] for key in scores.keys() & source.keys()):
            raise ValueError(f'{source_path} disagrees with an existing fit.')
        new_scores = {key: mse for key, mse in source.items() if key not in scores}
        imported.update(new_scores)
        scores.update(new_scores)
    jobs = []
    for fit_setting in fit_settings:
        missing = [
            step
            for step in steps
            if (*fit_setting, step) not in scores
        ]
        if missing:
            jobs.append((*fit_setting, args.lr, missing))
    print(f'Imported {len(imported)} baseline checkpoints. '
          f'Running {len(jobs)}/{len(fit_settings)} fits with missing checkpoints.', flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with path.open('a', newline='') as run_file, closing(fit_missing(jobs, args.jobs, fit_run)) as results:
        rows = csv.writer(run_file)
        if not resuming:
            rows.writerow([*FIT_FIELDS, *DESIGN_FIELDS, *width_fields, 'fit_mse'])
        rows.writerows([*key, *design, *model_widths(*key[:2], key[3])[:len(width_fields)], mse]
                       for key, mse in imported.items())
        run_file.flush()
        for done, new_scores in enumerate(results, start=1):
            rows.writerows([*key, *design, *model_widths(*key[:2], key[3])[:len(width_fields)], mse]
                           for key, mse in new_scores.items())
            run_file.flush()
            scores.update(new_scores)
            if done % 10 == 0 or done == len(jobs):
                print(f'Completed {done}/{len(jobs)} fits with missing checkpoints.', flush=True)

    means = {}
    with (args.output_dir / 'summary.csv').open('w', newline='') as summary_file:
        rows = csv.writer(summary_file)
        rows.writerow([*FIT_FIELDS[:4], 'steps', 'n_seeds', *DESIGN_FIELDS, *width_fields,
                       'fit_mse_mean', 'fit_mse_sd'])
        for dimension, budget, alpha, model in sorted(settings):
            for step in steps:
                seed_mse_values = [
                    scores[dimension, budget, alpha, model, seed, step]
                    for seed in args.seeds
                ]
                mean_mse = np.mean(seed_mse_values)
                rows.writerow([
                    dimension,
                    budget,
                    alpha,
                    model,
                    step,
                    len(seed_mse_values),
                    *design,
                    *model_widths(dimension, budget, model)[:len(width_fields)],
                    mean_mse,
                    np.std(seed_mse_values, ddof=1),
                ])
                means[dimension, budget, alpha, model, step] = mean_mse
    plot_fit_mse(args, steps[-1], means, models)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--dimensions', type=int, nargs='+', choices=BUDGETS, default=list(BUDGETS),
                        help='Number of input coordinates')
    parser.add_argument('--alphas', type=float, nargs='+', default=[1, 2, 4], help='Fourier decay exponents')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2],
                        help='Seeds for the Fourier phases and model initialization')
    parser.add_argument('--steps', type=int, nargs='+', default=[1000, 2000, 4000, 8000],
                        help='Full-batch Adam checkpoints')
    parser.add_argument('--lr', type=float, default=0.01, help='Constant Adam learning rate')
    parser.add_argument('--jobs', type=int, default=1, help='Parallel CPU fitting workers')
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument('--add-second-hidden-layer', action='store_true',
                          help='Include a two-hidden-layer version of each model family')
    variants.add_argument('--add-third-hidden-layer', action='store_true',
                          help='Extend the comparison to three hidden layers')
    parser.add_argument('--kan-bias-test', action='store_true',
                        help='Compare PhyKANs with and without trainable node biases')
    parser.add_argument('--reuse-runs', type=Path, nargs='+', default=[],
                        help='Import compatible checkpoints from existing run CSVs')
    parser.add_argument('--output-dir', type=Path,
                        help='Output directory. Resumes compatible runs.')
    args = parser.parse_args()
    if not np.isfinite(args.alphas).all() or not np.isfinite(args.lr) or args.lr <= 0:
        parser.error('--alphas must be finite and --lr must be positive')
    if any(len(set(values)) != len(values) for values in (args.dimensions, args.alphas, args.seeds)):
        parser.error('--dimensions, --alphas and --seeds require distinct values')
    if len(args.seeds) < 2 or min(args.seeds) < 0 or min(args.steps) < 0 or args.jobs < 1:
        parser.error('Use at least two non-negative seeds, non-negative steps and at least one worker')
    if args.output_dir is None:
        output_dir = 'Fourier_ND_results'
        if args.add_second_hidden_layer:
            output_dir = 'Fourier_ND_depth_standard_results'
        if args.kan_bias_test:
            output_dir = 'Fourier_ND_KAN_bias_results'
        if args.add_third_hidden_layer:
            output_dir = 'Fourier_ND_KAN_bias_3hidden_results' if args.kan_bias_test else 'Fourier_ND_depth_3hidden_results'
        args.output_dir = result_directory(REVIEW_RESPONSES_ROOT, output_dir)
    torch.set_num_threads(1)
    run_test(args)
