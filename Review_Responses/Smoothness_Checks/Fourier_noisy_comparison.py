#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train the matched Fourier models on noisy targets and score the clean function."""

import argparse
import csv
from collections import defaultdict
from contextlib import closing
from functools import lru_cache, partial
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch
from torch.nn.functional import mse_loss

from Fourier_1D import fourier_smoothness_test as target_1d
from Fourier_1D_KAN_test import fit_missing, fourier_data as data_1d
from Fourier_KAN_lbfgs_sweep import Fit as KANFit
from Fourier_KAN_lbfgs_sweep import fit_to_plateau, load_manifest as load_kan
from Fourier_KAN_lbfgs_sweep import read_completed as read_kan
from Fourier_MLP_lbfgs_sweep import Fit as MLPFit
from Fourier_MLP_lbfgs_sweep import PLATEAU, WARMUP_STEPS, fit_run as fit_mlp
from Fourier_MLP_lbfgs_sweep import load_manifest as load_mlp, read_results
from Fourier_ND import fourier_smoothness_test as target_nd
from Fourier_ND_benchmark import BUDGETS, N_HARMONICS, N_POINTS, fourier_data as data_nd
from Fourier_result_paths import (KAN_ADAM_LBFGS_RESULTS, KAN_LBFGS_RESULTS,
                                  MLP_ADAM_LBFGS_RESULTS, NOISY_TARGET_RESULTS,
                                  REVIEW_RESPONSES_ROOT, result_directory)


TEST_SEED = 1
NOISE_SEED = 5001
KEY_FIELDS = ('dimensions', 'nominal_parameters', 'alpha', 'model', 'seed')
METRICS = ('best_mse', 'clean_train_mse', 'clean_test_mse', 'clean_fit_reference_mse')
DIAGNOSTICS = ('optimizer_calls', 'closure_evaluations', 'total_gradient_evaluations',
               'plateau_improvement', 'gradient_inf_norm', 'stop_reason', 'worker_seconds')
RUN_FIELDS = (*KEY_FIELDS, 'trainable_parameters', 'noise_std', 'noise_seed', 'test_seed',
              *METRICS, *DIAGNOSTICS)


def comparison_key(fit):
    if isinstance(fit, MLPFit):
        return fit.dimensions, fit.budget, fit.alpha, fit.model, fit.seed
    depth = len(fit.filters) - 1
    name = ('kan_shallow' if depth == 0 else 'kan_hidden' if depth == 1
            else f'kan_hidden_{depth}')
    bias_parameter_count = sum(fit.shape[1:]) if fit.node_biases else 0
    if bias_parameter_count:
        name += '_bias'
    return (
        fit.dimensions,
        fit.parameters - bias_parameter_count,
        fit.alpha,
        name,
        fit.seed,
    )


def load_fits(root):
    protocol = tuple(PLATEAU.values())
    kan_manifest = load_kan(root)
    cold = read_kan(result_directory(root, KAN_LBFGS_RESULTS) / 'runs.csv', kan_manifest, protocol)
    kan = read_kan(result_directory(root, KAN_ADAM_LBFGS_RESULTS) / 'runs.csv',
                   kan_manifest, protocol, warmup_steps=WARMUP_STEPS, cold=cold)
    mlp_manifest = load_mlp(root)
    mlp = read_results(result_directory(root, MLP_ADAM_LBFGS_RESULTS) / 'runs.csv', mlp_manifest)
    if kan.keys() != kan_manifest.keys() or mlp.keys() != mlp_manifest.keys():
        raise ValueError('Complete clean reference sweeps are required.')
    baseline = {fit: float(row['best_mse']) for fit, row in kan.items()
                if row['family'] != 'nd_width'}
    baseline.update((fit, float(row['best_mse'])) for fit, row in mlp.items())
    owners = {comparison_key(fit): fit for fit in baseline}
    if len(owners) != len(baseline):
        raise ValueError('Duplicate model configuration in the source sweeps.')
    return baseline, owners


@lru_cache(maxsize=128)
def make_data(dim, alpha, seed, noise_std):
    train_inputs, clean_train_targets = (
        data_1d(alpha, seed)
        if dim == 1
        else data_nd(dim, alpha, seed)
    )
    rng = np.random.default_rng(np.random.SeedSequence([NOISE_SEED, dim, seed]))
    label_noise = torch.tensor(
        rng.normal(0, noise_std, size=clean_train_targets.shape),
        dtype=clean_train_targets.dtype,
    )
    sampler = torch.quasirandom.SobolEngine(max(BUDGETS), scramble=True, seed=TEST_SEED)
    test_inputs = sampler.draw(N_POINTS, dtype=torch.float64)[:, :dim]
    if dim == 1:
        clean_test_targets = target_1d(
            test_inputs[:, 0].numpy(),
            N_HARMONICS,
            alpha,
            seed=seed,
        )
    else:
        clean_test_targets = target_nd(
            test_inputs.numpy().T,
            N_HARMONICS,
            alpha,
            seed=seed,
        )
    noisy_train_targets = clean_train_targets + label_noise
    return (
        train_inputs,
        noisy_train_targets,
        clean_train_targets,
        test_inputs.float().contiguous(),
        torch.tensor(clean_test_targets, dtype=clean_train_targets.dtype).unsqueeze(1),
    )


def fit_run(fit, *, noise_std):
    train_inputs, noisy_train_targets, clean_train_targets, test_inputs, test_targets = make_data(
        fit.dimensions,
        fit.alpha,
        fit.seed,
        noise_std,
    )
    selected = None

    def capture(model):
        nonlocal selected
        selected = model, [param.detach().clone() for param in model.parameters()]

    is_kan = isinstance(fit, KANFit)
    if is_kan:
        _, result = fit_to_plateau(fit, **PLATEAU, warmup_steps=WARMUP_STEPS,
                                   data=(train_inputs, noisy_train_targets),
                                   on_improvement=capture)
    else:
        _, result = fit_mlp(
            fit,
            data=(train_inputs, noisy_train_targets),
            on_improvement=capture,
        )

    model, weights = selected
    model.eval()
    with torch.no_grad():
        for current, best in zip(model.parameters(), weights, strict=True):
            current.copy_(best)
        train_prediction = model(train_inputs)
        test_prediction = model(test_inputs)
        prediction, test_prediction = (
            (train_prediction[-1], test_prediction[-1])
            if is_kan
            else (train_prediction, test_prediction)
        )
        restored_mse = mse_loss(prediction, noisy_train_targets).item()
        metrics = dict(
            clean_train_mse=mse_loss(prediction, clean_train_targets).item(),
            clean_test_mse=mse_loss(test_prediction, test_targets).item(),
        )
    if not np.isclose(restored_mse, result['best_mse'], rtol=1e-6, atol=0):
        raise RuntimeError(f'The selected weights do not match the best noisy training MSE: {fit}.')
    if not all(np.isfinite(value) for value in metrics.values()):
        raise RuntimeError(f'Non-finite clean evaluation MSE for {fit}.')
    row = {name: result[name] for name in ('best_mse', *DIAGNOSTICS)}
    row.update(metrics)
    return fit, row


def read_completed(path, baseline, owners, noise_std):
    completed = {}
    with path.open(newline='') as stream:
        rows = csv.DictReader(stream)
        if tuple(rows.fieldnames or ()) != RUN_FIELDS:
            raise ValueError(f'Unexpected noisy comparison fields in {path}.')
        for row in rows:
            key = (int(row['dimensions']), int(row['nominal_parameters']), float(row['alpha']),
                   row['model'], int(row['seed']))
            fit = owners[key]
            if (fit in completed or float(row['noise_std']) != noise_std
                    or int(row['noise_seed']) != NOISE_SEED or int(row['test_seed']) != TEST_SEED
                    or int(row['trainable_parameters']) != fit.parameters
                    or float(row['clean_fit_reference_mse']) != baseline[fit]
                    or any(not np.isfinite(float(row[name])) or float(row[name]) < 0 for name in METRICS)):
                raise ValueError(f'Invalid or incompatible saved fit in {path}: {fit}.')
            completed[fit] = row
    return completed


def write_summary(path, completed):
    groups = defaultdict(list)
    for fit, row in completed.items():
        groups[*comparison_key(fit)[:-1], fit.parameters].append(row)
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow((*KEY_FIELDS[:-1], 'trainable_parameters', 'n_seeds',
                         *(f'{name}_{stat}' for name in METRICS for stat in ('median', 'mean'))))
        for key, rows in sorted(groups.items()):
            errors = [[float(row[name]) for row in rows] for name in METRICS]
            writer.writerow((*key, len(rows), *(stat(values) for values in errors for stat in (median, mean))))


def run_sweep(args):
    baseline, owners = load_fits(args.source_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / 'runs.csv'
    resuming = path.exists() and path.stat().st_size > 0
    completed = read_completed(path, baseline, owners, args.noise_std) if resuming else {}
    pending = sorted(baseline.keys() - completed.keys(),
                     key=lambda fit: (-fit.parameters, comparison_key(fit)))
    if args.limit:
        pending = pending[:args.limit]
    print(f'{len(baseline):,} fits. Reusing {len(completed):,}, running {len(pending):,}.', flush=True)
    worker = partial(fit_run, noise_std=args.noise_std)
    with path.open('a', newline='') as stream, closing(fit_missing(pending, args.jobs, worker)) as results:
        writer = csv.DictWriter(stream, fieldnames=RUN_FIELDS)
        if not resuming:
            writer.writeheader()
            stream.flush()
        for done, (fit, row) in enumerate(results, start=1):
            row.update(zip(KEY_FIELDS, comparison_key(fit)))
            row.update(trainable_parameters=fit.parameters, noise_std=args.noise_std,
                       noise_seed=NOISE_SEED, test_seed=TEST_SEED,
                       clean_fit_reference_mse=baseline[fit])
            writer.writerow(row)
            stream.flush()
            completed[fit] = row
            if done % 50 == 0 or done == len(pending):
                print(f'Completed {len(completed):,}/{len(baseline):,} fits.', flush=True)
    if completed.keys() == baseline.keys():
        write_summary(args.output_dir / 'summary.csv', completed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, default=REVIEW_RESPONSES_ROOT)
    parser.add_argument('--output-dir', type=Path,
                        default=result_directory(REVIEW_RESPONSES_ROOT, NOISY_TARGET_RESULTS))
    parser.add_argument('--noise-std', type=float, default=.05)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.jobs < 1 or args.limit is not None and args.limit < 1:
        parser.error('--jobs and --limit must be positive')
    if not np.isfinite(args.noise_std) or args.noise_std <= 0:
        parser.error('--noise-std must be positive and finite')
    torch.set_num_threads(1)
    run_sweep(args)
