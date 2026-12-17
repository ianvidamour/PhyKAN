#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Measure clean held-out error as Gaussian training-label noise increases."""

import argparse
import csv
from contextlib import closing
from fcntl import LOCK_EX, LOCK_NB, flock
from functools import partial
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import median

import torch
from matplotlib.figure import Figure
from torch.nn.functional import mse_loss

from Fourier_1D_KAN_test import fit_at_steps as fit_kan, fit_missing
from Fourier_1D_MLP_test import fit_at_steps as fit_mlp
from Fourier_ND_adam_30k_sweep import LEARNING_RATE, MODELS, SEEDS, STEPS, build_model, settings
from Fourier_ND_benchmark import DESIGN_SEED, N_HARMONICS, N_POINTS
from Fourier_noise_sweep import LEVELS
from Fourier_noisy_comparison import NOISE_SEED, TEST_SEED, make_data
from Fourier_result_paths import REVIEW_RESPONSES_ROOT, result_directory
from Plot_Fourier_KAN_MLP_comparison import COLORS, MLPS


DIMENSIONS = 5
BUDGET = 210
DEPTH = 3
ALPHA = 4
ALPHAS = (1, 1.5, 2, 2.5, 3, 3.5, 4)
OUTPUT = 'Fourier_5D_adam_noise_results'
FIELDS = ('dimensions', 'nominal_parameters', 'trainable_parameters', 'depth', 'model',
          'hidden_widths', 'filters_per_layer', 'alpha', 'seed', 'noise_std', 'steps',
          'learning_rate', 'n_points', 'n_harmonics', 'sobol_seed', 'noise_seed', 'test_seed')
METRICS = ('noisy_train_mse', 'clean_train_mse', 'clean_test_mse')


def measurement_fields(job, steps):
    setting, noise_std = job
    dim, budget, actual, depth, model, widths, filters, alpha, seed = setting
    return (dim, budget, actual, depth, model, '/'.join(map(str, widths)),
            '/'.join(map(str, filters)), f'{alpha:g}', seed, noise_std, steps,
            LEARNING_RATE, N_POINTS, N_HARMONICS, DESIGN_SEED, NOISE_SEED, TEST_SEED)


def fit_run(job, *, steps):
    (dim, _, actual, _, family, widths, filters, alpha, seed), noise_std = job
    inputs, targets, clean_targets, test_inputs, test_targets = make_data(dim, alpha, seed, noise_std)
    model = build_model(dim, family, widths, filters, seed)
    if sum(parameter.numel() for parameter in model.parameters()) != actual:
        raise ValueError(f'Unexpected trainable parameter count for {job}.')
    if family == 'kan':
        _, prediction, training_mse = next(fit_kan(model, inputs, targets, (steps,)))
        with torch.no_grad():
            test_prediction = model(test_inputs)[-1]
    else:
        _, training_mse = next(fit_mlp(model, inputs, targets, (steps,), LEARNING_RATE))
        model.eval()
        with torch.no_grad():
            prediction = model(inputs)
            test_prediction = model(test_inputs)
    metrics = (training_mse, mse_loss(prediction, clean_targets).item(),
               mse_loss(test_prediction, test_targets).item())
    if any(not isfinite(value) or value <= 0 for value in metrics):
        raise ValueError(f'Expected positive, finite MSE for {job}.')
    return job, metrics


def plot_results(path, results, steps, alpha=ALPHA):
    fig = Figure(figsize=(8, 5.2), layout='constrained')
    ax = fig.subplots()
    x = [100 * noise_std for noise_std in LEVELS]
    for model in MODELS:
        samples = [[results[model, noise_std, seed][-1] for seed in SEEDS]
                   for noise_std in LEVELS]
        label = 'PhyKAN' if model == 'kan' else MLPS[model]
        ax.vlines(x, [min(values) for values in samples], [max(values) for values in samples],
                  color=COLORS[model], alpha=.3)
        ax.semilogy(x, [median(values) for values in samples], color=COLORS[model],
                    marker='o', label=label)
    ax.set_xticks(x)
    ax.set_xlabel('Gaussian training-label noise SD (% of clean target SD)')
    ax.set_ylabel('Median MSE on clean held-out points')
    ax.set_title(f'5D Fourier targets · α = {alpha:g} · {BUDGET} parameters · {DEPTH} hidden layers')
    fig.suptitle(f'Noise response after {steps:,} Adam steps')
    fig.supxlabel('Bars show the range across three matched seeds.')
    ax.grid(axis='y', alpha=.2)
    ax.legend(frameon=False)
    fig.savefig(path, dpi=200)


def run_sweep(output, steps, jobs, alphas=(ALPHA,)):
    layouts = [setting for setting in settings()
               if setting[0] == DIMENSIONS and setting[1:4] == (BUDGET, BUDGET, DEPTH)
               and setting[-2] == ALPHA]
    if {(setting[4], setting[-1]) for setting in layouts} != set(product(MODELS, SEEDS)):
        raise ValueError('Expected an exactly matched architecture for each model and seed.')
    work_by_alpha = {
        alpha: [((*setting[:-2], alpha, setting[-1]), noise_std)
                for noise_std, setting in product(LEVELS, layouts)]
        for alpha in ALPHAS
    }
    expected = {tuple(map(str, measurement_fields(job, steps))): job
                for work in work_by_alpha.values() for job in work}
    work = [job for alpha in alphas for job in work_by_alpha[alpha]]
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'runs.csv'
    completed = {}
    with path.open('a+', newline='') as stream:
        try:
            flock(stream, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f'Another sweep is writing {path}.')
        stream.seek(0)
        reader = csv.DictReader(stream)
        if reader.fieldnames and tuple(reader.fieldnames) != (*FIELDS, *METRICS):
            raise ValueError(f'Unexpected columns in {path}.')
        for row in reader:
            key = tuple(row[field] for field in FIELDS)
            metrics = tuple(float(row[field]) for field in METRICS)
            if key not in expected or expected[key] in completed or any(
                    not isfinite(value) or value <= 0 for value in metrics):
                raise ValueError(f'Invalid or incompatible measurement in {path}.')
            completed[expected[key]] = metrics
        stream.seek(0, 2)
        writer = csv.writer(stream)
        if not stream.tell():
            writer.writerow((*FIELDS, *METRICS))
            stream.flush()
        pending = [job for job in work if job not in completed]
        print(f'{len(work) - len(pending)}/{len(work)} saved. Running {len(pending)} fits.', flush=True)
        remaining = {alpha: sum(job not in completed for job in work_by_alpha[alpha])
                     for alpha in alphas}

        def save_plot(alpha):
            by_model = {(setting[4], noise_std, setting[-1]): completed[setting, noise_std]
                        for setting, noise_std in work_by_alpha[alpha]}
            suffix = '' if alpha == ALPHA else f'_alpha_{alpha:g}'
            figure_path = output / f'noise_response{suffix}_{steps}_steps.png'
            plot_results(figure_path, by_model, steps, alpha)
            print(f'Saved {figure_path}', flush=True)

        for alpha in alphas:
            if remaining[alpha] == 0:
                save_plot(alpha)
        with closing(fit_missing(pending, jobs, partial(fit_run, steps=steps))) as results:
            for done, (job, metrics) in enumerate(results, start=len(work) - len(pending) + 1):
                writer.writerow((*measurement_fields(job, steps), *metrics))
                stream.flush()
                completed[job] = metrics
                print(f'Saved {done}/{len(work)} fits.', flush=True)
                alpha = job[0][-2]
                remaining[alpha] -= 1
                if remaining[alpha] == 0:
                    save_plot(alpha)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path,
                        default=result_directory(REVIEW_RESPONSES_ROOT, OUTPUT))
    parser.add_argument('--steps', type=int, default=STEPS)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--alphas', nargs='+', type=float, choices=ALPHAS, default=(ALPHA,))
    args = parser.parse_args()
    if args.steps < 1 or args.jobs < 1:
        parser.error('--steps and --jobs must be positive')
    if len(set(args.alphas)) != len(args.alphas):
        parser.error('--alphas must be distinct')
    torch.set_num_threads(1)
    run_sweep(args.output_dir, args.steps, args.jobs, args.alphas)
