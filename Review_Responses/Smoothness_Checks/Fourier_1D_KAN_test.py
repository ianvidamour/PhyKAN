#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Measure in-sample approximation error of a single PhyKAN edge on 1D Fourier targets."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
from itertools import product
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure

from Fourier_1D import fourier_smoothness_test
from Fourier_result_paths import REVIEW_RESPONSES_ROOT, result_directory
from PhyKAN_Util_v2 import PhyKAN_v2


RUN_COLUMNS = ('alpha', 'filters', 'seed', 'steps', 'learning_rate', 'n_points', 'fit_mse')
HARMONIC_COUNT = 100
COARSE_GRID_POINTS = 256
FINE_GRID_POINTS = 1024
FILTER_ALPHA = 3.65
FILTER_BETA = 1.9


def make_edge(Nfilters, seed, low_pass, high_pass, lr, *, layers=1, dimensions=1,
              hidden_units=1, node_biases=False):
    torch.manual_seed(seed)
    # The Fourier grid spans [0, 1]. Map it across the tunable cutoff range.
    shape = [dimensions] + [hidden_units] * (layers - 1) + [1]
    return PhyKAN_v2(shape, Nfilters, low_pass, high_pass, lr=lr,
                     filter_alpha=FILTER_ALPHA, filter_beta=FILTER_BETA,
                     encode_alpha=FILTER_ALPHA, encode_beta=FILTER_BETA,
                     normalised_input=True, node_biases=node_biases)


def fourier_grid():
    # Combine both original grids. Sort the points for plotting a continuous trace.
    coarse_grid = np.arange(COARSE_GRID_POINTS) / COARSE_GRID_POINTS
    fine_grid = (np.arange(FINE_GRID_POINTS) + 0.5) / FINE_GRID_POINTS
    return np.sort(np.r_[coarse_grid, fine_grid])


def fourier_data(alpha, seed):
    input_points = fourier_grid()
    target_values = fourier_smoothness_test(
        input_points, HARMONIC_COUNT, alpha, seed=seed
    )
    return (
        torch.tensor(input_points, dtype=torch.float32).unsqueeze(1),
        torch.tensor(target_values, dtype=torch.float32).unsqueeze(1),
    )


def fit_at_steps(model, Xin, Yin, checkpoints):
    previous_step = 0
    for step in checkpoints:
        model.train()
        for _ in range(previous_step, step):
            model.train(Xin, Yin, penalty=False, stability_penalty=False)
        previous_step = step

        model.eval()
        with torch.no_grad():
            prediction = model(Xin)[-1]
            fit_mse = model.lossfn(prediction, Yin).item()
        yield step, prediction, fit_mse


def plot_fit_mse(alphas, sizes, fit_mse, step, output, *,
                 size_label='Filters on the edge', model_name='[1, 1] PhyKAN'):
    fig = Figure(figsize=(8, 5), layout='constrained')
    ax = fig.subplots()
    heatmap = ax.imshow(fit_mse, aspect='auto', cmap='viridis')
    ax.set_xticks(range(len(sizes)), labels=sizes)
    ax.set_yticks(range(len(alphas)), labels=[f'{alpha:g}' for alpha in alphas])
    ax.set_xlabel(size_label)
    ax.set_ylabel('Fourier decay exponent α')
    ax.set_title(f'{model_name} approximation error after {step:,} steps')
    fig.colorbar(heatmap, ax=ax, label='Mean in-sample MSE across seeds')
    fig.savefig(output, dpi=150)


def fit_run(job, *, layers=1):
    alpha, filter_count, seed, learning_rate, checkpoints = job
    folder = Path(__file__).resolve().parent
    low_pass = np.load(folder / 'LowFilterVals.npy')
    high_pass = np.load(folder / 'HighFilterVals.npy')
    inputs, targets = fourier_data(alpha, seed)
    model = make_edge(
        filter_count // layers,
        seed,
        low_pass,
        high_pass,
        learning_rate,
        layers=layers,
    )
    scores = {}
    for step, _, fit_mse in fit_at_steps(model, inputs, targets, checkpoints):
        if not np.isfinite(fit_mse):
            raise RuntimeError(f'Non-finite MSE for alpha={alpha:g}, filters={filter_count}, '
                               f'seed={seed}, step={step}')
        scores[alpha, filter_count, seed, step] = fit_mse
    return scores


def fit_missing(jobs, workers, fit=fit_run):
    if workers == 1 or not jobs:
        yield from map(fit, jobs)
        return

    pool = ProcessPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,))
    try:
        for future in as_completed([pool.submit(fit, job) for job in jobs]):
            yield future.result()
    finally:
        pool.shutdown(cancel_futures=True)


def read_runs(path, keys, lr, n_points, *, resume=False, size_column='filters', metadata=None):
    scores = {}
    metadata = metadata or {}
    columns = ('alpha', size_column, *RUN_COLUMNS[2:], *metadata)
    with path.open(newline='') as run_file:
        rows = csv.DictReader(run_file)
        if tuple(rows.fieldnames or ()) != columns:
            raise ValueError(f'Expected columns {columns} at {path}')
        for row in rows:
            if any(row[name] != value for name, value in metadata.items()):
                raise ValueError(f'{path} contains results for a different model.')
            key = (float(row['alpha']), int(row[size_column]), int(row['seed']), int(row['steps']))
            if key not in keys or float(row['learning_rate']) != lr or int(row['n_points']) != n_points:
                if resume:
                    raise ValueError(f'{path} contains a different sweep. Use a new --output-dir.')
                continue
            fit_mse = float(row['fit_mse'])
            if not np.isfinite(fit_mse) or fit_mse < 0 or (
                    key in scores and scores[key] != fit_mse
            ):
                raise ValueError(f'Invalid or conflicting MSE for {key} in {path}')
            scores[key] = fit_mse
    return scores


def run_test(args, *, fit_worker=fit_run, size_column='filters',
             size_label='Filters on the edge', model_name='[1, 1] PhyKAN', metadata=None):
    metadata = metadata or {}
    checkpoints = sorted(set(args.steps))
    sizes = getattr(args, size_column)
    fit_settings = list(product(args.alphas, sizes, args.seeds))
    expected_keys = {
        (*fit_setting, step)
        for fit_setting in fit_settings
        for step in checkpoints
    }
    n_points = len(fourier_grid())
    run_path = args.output_dir / 'runs.csv'
    if args.reuse_runs and args.reuse_runs.resolve() == run_path.resolve():
        raise ValueError('Use a different --output-dir to preserve the source runs CSV.')
    resuming = run_path.exists() and run_path.stat().st_size > 0
    scores = read_runs(run_path, expected_keys, args.lr, n_points, resume=True,
                      size_column=size_column, metadata=metadata) if resuming else {}
    imported = {}
    if args.reuse_runs:
        source = read_runs(
            args.reuse_runs,
            expected_keys,
            args.lr,
            n_points,
            size_column=size_column,
            metadata=metadata,
        )
        if any(scores[key] != source[key] for key in scores.keys() & source.keys()):
            raise ValueError(f'{run_path} disagrees with {args.reuse_runs} for an existing fit.')
        imported = {key: mse for key, mse in source.items() if key not in scores}
        scores.update(imported)

    jobs = []
    for fit_setting in sorted(fit_settings, key=lambda fit: -fit[1]):
        missing = [
            step
            for step in checkpoints
            if (*fit_setting, step) not in scores
        ]
        if missing:
            jobs.append((*fit_setting, args.lr, missing))
    print(f'Reusing {len(fit_settings)-len(jobs)}/{len(fit_settings)} completed fits. '
          f'Running {len(jobs)} fits with missing checkpoints.', flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with run_path.open('a', newline='') as run_file, closing(fit_missing(jobs, args.jobs, fit_worker)) as results:
        runs = csv.writer(run_file)
        if not resuming:
            runs.writerow(['alpha', size_column, *RUN_COLUMNS[2:], *metadata])
        runs.writerows([*key, args.lr, n_points, mse, *metadata.values()] for key, mse in imported.items())
        run_file.flush()
        for done, new_scores in enumerate(results, start=1):
            runs.writerows(
                [*key, args.lr, n_points, mse, *metadata.values()]
                for key, mse in new_scores.items()
            )
            run_file.flush()
            scores.update(new_scores)
            if done % 10 == 0 or done == len(jobs):
                print(f'Completed {done}/{len(jobs)} fits with missing checkpoints.', flush=True)

    final_mean_mse = np.empty((len(args.alphas), len(sizes)))
    with (args.output_dir / 'summary.csv').open('w', newline='') as summary_file:
        summary = csv.writer(summary_file)
        summary.writerow(['alpha', size_column, 'steps', 'n_seeds', 'n_points',
                          'fit_mse_mean', 'fit_mse_sd', *metadata])
        for i, alpha in enumerate(args.alphas):
            for j, size in enumerate(sizes):
                for step in checkpoints:
                    seed_mse_values = [
                        scores[alpha, size, seed, step]
                        for seed in args.seeds
                    ]
                    mse_mean = np.mean(seed_mse_values)
                    mse_sd = np.std(seed_mse_values, ddof=1)
                    summary.writerow([alpha, size, step, len(args.seeds), n_points, mse_mean, mse_sd,
                                      *metadata.values()])
                    print(f'alpha={alpha:g}, {size_column}={size:2d}, steps={step:5d}, '
                          f'fit MSE={mse_mean:.6g} ± {mse_sd:.6g}', flush=True)
                    if step == checkpoints[-1]:
                        final_mean_mse[i, j] = mse_mean

    plot_fit_mse(args.alphas, sizes, final_mean_mse, checkpoints[-1],
                 args.output_dir / 'fit_mse.png', size_label=size_label, model_name=model_name)


def parse_args(description, output_dir, *, size_column='filters',
               size_help='Filter counts to try on the single edge', configure_parser=None,
               layers=1):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--alphas', type=float, nargs='+',
                        default=[1, 1.125, 1.25, 1.375, 1.5, 1.75, 2, 2.25, 2.5, 3, 3.5, 4],
                        help='Fourier decay exponents, with larger values giving smoother targets')
    default_sizes = [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 32]
    parser.add_argument(f'--{size_column}', type=int, nargs='+',
                        default=[size for size in default_sizes if size % layers == 0],
                        help=size_help)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(10)),
                        help='Seeds for the Fourier phases and model initialization')
    parser.add_argument('--steps', type=int, nargs='+', default=[1000, 2000, 4000, 8000],
                        help='Full-batch Adam checkpoints per fit, with 0 for the initial fit')
    parser.add_argument('--lr', type=float, default=0.01, help='Constant Adam learning rate')
    parser.add_argument('--jobs', type=int, default=1, help='Number of parallel CPU fitting workers')
    parser.add_argument('--reuse-runs', type=Path, help='Import compatible fits from an earlier runs.csv')
    parser.add_argument('--output-dir', type=Path, default=Path(output_dir) if output_dir else None,
                        help='Directory for the run CSV, summary CSV and heatmap. Resumes compatible runs.')
    if configure_parser is not None:
        configure_parser(parser)
    args = parser.parse_args()
    if not np.isfinite(args.alphas).all():
        parser.error('--alphas must be finite')
    sizes = getattr(args, size_column)
    if min(sizes) < 1 or not np.isfinite(args.lr) or args.lr <= 0:
        parser.error(f'--{size_column} and --lr must be positive')
    if any(size % layers for size in sizes):
        parser.error(f'--{size_column} values must be divisible by {layers} for equal allocation across edges')
    if min(args.steps) < 0:
        parser.error('--steps must be non-negative')
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    if len(set(args.alphas)) != len(args.alphas) or len(set(sizes)) != len(sizes):
        parser.error(f'--alphas and --{size_column} must each contain distinct values')
    if len(set(args.seeds)) != len(args.seeds) or len(args.seeds) < 2 or min(args.seeds) < 0:
        parser.error('--seeds requires at least two distinct non-negative integers')
    return args


if __name__ == '__main__':
    output_dir = result_directory(REVIEW_RESPONSES_ROOT, 'Fourier_1D_KAN_results_12x12')
    args = parse_args(__doc__, output_dir)
    torch.set_num_threads(1)
    run_test(args)
