#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rerun the Fourier MLP controls with Adam warm-up followed by L-BFGS."""

import argparse
import csv
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import mse_loss

from Fourier_1D_KAN_test import fit_missing, fourier_data as data_1d
from Fourier_1D_MLP_test import ACTIVATIONS, make_mlp
from Fourier_KAN_lbfgs_sweep import WARMUP_LR, lbfgs_plateau
from Fourier_ND_benchmark import DESIGN_SEED, N_HARMONICS, N_POINTS
from Fourier_ND_benchmark import fourier_data as data_nd, make_model, model_widths
from Fourier_result_paths import MLP_ADAM_LBFGS_RESULTS, REVIEW_RESPONSES_ROOT, result_directory


WARMUP_STEPS = 500
PLATEAU = dict(plateau_calls=5, plateau_atol=1e-9, plateau_rtol=1e-6)
KEY_FIELDS = ('dimensions', 'nominal_parameters', 'model', 'alpha', 'seed')
FIELDS = (*KEY_FIELDS, 'trainable_parameters', 'adam_warmup_steps', 'adam_warmup_lr',
          *PLATEAU, 'initial_mse', 'warmup_mse', 'best_mse', 'final_mse', 'adam_best_mse',
          'optimizer_calls', 'closure_evaluations', 'total_gradient_evaluations',
          'worker_seconds', 'plateau_improvement', 'gradient_inf_norm', 'stop_reason')


@dataclass(frozen=True)
class Fit:
    dimensions: int
    budget: int
    model: str
    alpha: float
    seed: int

    @property
    def key(self):
        return self.dimensions, self.budget, self.model, self.alpha, self.seed

    @property
    def parameters(self):
        if self.dimensions == 1:
            return self.budget
        return model_widths(self.dimensions, self.budget, self.model).actual_parameters


def load_manifest(root):
    sources = [('Fourier_1D_MLP_results_12x12', 'silu'),
               ('Fourier_1D_MLP_relu_results_12x12', 'relu'),
               ('Fourier_1D_MLP_sigmoid_results_12x12', 'sigmoid'),
               ('Fourier_ND_depth_3hidden_results', None)]
    scores = {}
    for folder, activation in sources:
        directory = result_directory(root, folder)
        with (directory / 'runs.csv').open(newline='') as stream:
            for row in csv.DictReader(stream):
                if activation:
                    if row.get('activation', activation) != activation:
                        raise ValueError(f'Unexpected activation in {folder}.')
                    dim, budget, model = 1, 3 * int(row['width']), activation
                else:
                    model = row['model']
                    if model.split('_')[0] not in ACTIVATIONS:
                        continue
                    dim, budget = int(row['dimensions']), int(row['parameters'])
                    if int(row['n_harmonics']) != N_HARMONICS or int(row['sobol_seed']) != DESIGN_SEED:
                        raise ValueError(f'Unexpected Fourier design in {folder}.')
                if int(row['n_points']) != N_POINTS or float(row['learning_rate']) != WARMUP_LR:
                    raise ValueError(f'Unexpected baseline protocol in {folder}.')
                fit = Fit(dim, budget, model, float(row['alpha']), int(row['seed']))
                if not activation and fit.parameters != int(row['actual_parameters']):
                    raise ValueError(f'Unexpected parameter count for {fit}.')
                mse = float(row['fit_mse'])
                if not np.isfinite(mse) or mse < 0:
                    raise ValueError(f'Invalid baseline MSE for {fit}.')
                scores[fit] = min(mse, scores.get(fit, float('inf')))
    return scores


def fit_run(fit, *, data=None, on_improvement=None, verification_calls=0, max_optimizer_calls=None):
    if fit.dimensions == 1:
        inputs, targets = data if data is not None else data_1d(fit.alpha, fit.seed)
        model = make_mlp(fit.budget // 3, fit.seed, fit.model)
    else:
        inputs, targets = data if data is not None else data_nd(fit.dimensions, fit.alpha, fit.seed)
        model = make_model(fit.dimensions, fit.budget, fit.model, fit.seed, WARMUP_LR)
    parameters = tuple(model.parameters())
    if sum(param.numel() for param in parameters) != fit.parameters:
        raise ValueError(f'Unexpected trainable parameter count for {fit}.')

    def loss_fn():
        return mse_loss(model(inputs), targets)

    adam = torch.optim.Adam(parameters, lr=WARMUP_LR)
    lbfgs = torch.optim.LBFGS(parameters, lr=1.0, max_iter=20, history_size=100,
                             tolerance_grad=1e-7, tolerance_change=1e-9,
                             line_search_fn='strong_wolfe')

    def take_step():
        evaluations = 0

        def closure():
            nonlocal evaluations
            lbfgs.zero_grad()
            loss = loss_fn()
            loss.backward()
            evaluations += 1
            return loss

        lbfgs.step(closure)
        return evaluations

    with torch.no_grad():
        initial_mse = loss_fn().item()
    capture = None if on_improvement is None else lambda: on_improvement(model)
    if capture is not None:
        capture()
    started = perf_counter()
    for _ in range(WARMUP_STEPS):
        adam.zero_grad()
        loss_fn().backward()
        adam.step()
    with torch.no_grad():
        warmup_mse = loss_fn().item()
    if not np.isfinite(warmup_mse):
        raise RuntimeError(f'Non-finite MSE after the Adam warm-up for {fit}.')
    if warmup_mse < initial_mse and capture is not None:
        capture()
    best_starting_mse = min(initial_mse, warmup_mse)
    result = lbfgs_plateau(loss_fn, take_step, parameters, best_starting_mse, **PLATEAU,
                           gradient_tolerance=lbfgs.param_groups[0]['tolerance_grad'], label=fit,
                           on_improvement=capture, verification_calls=verification_calls,
                           max_optimizer_calls=max_optimizer_calls)
    result.update(initial_mse=initial_mse, warmup_mse=warmup_mse,
                  worker_seconds=perf_counter() - started,
                  total_gradient_evaluations=WARMUP_STEPS + result['closure_evaluations'])
    return fit, result


def read_results(path, manifest):
    results = {}
    with path.open(newline='') as stream:
        rows = csv.DictReader(stream)
        if tuple(rows.fieldnames or ()) != FIELDS:
            raise ValueError(f'Unexpected result fields in {path}.')
        for row in rows:
            fit = Fit(int(row['dimensions']), int(row['nominal_parameters']), row['model'],
                      float(row['alpha']), int(row['seed']))
            if (fit in results or fit not in manifest or float(row['adam_best_mse']) != manifest[fit]
                    or int(row['trainable_parameters']) != fit.parameters
                    or int(row['adam_warmup_steps']) != WARMUP_STEPS
                    or float(row['adam_warmup_lr']) != WARMUP_LR
                    or any(float(row[name]) != value for name, value in PLATEAU.items())):
                raise ValueError(f'Incompatible or duplicate fit in {path}: {fit}.')
            results[fit] = row
    return results


def run_sweep(args):
    manifest = load_manifest(args.source_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / 'runs.csv'
    resuming = path.exists() and path.stat().st_size > 0
    completed = read_results(path, manifest) if resuming else {}
    jobs = sorted(manifest.keys() - completed.keys(),
                  key=lambda fit: (-fit.parameters, fit.dimensions, fit.model, fit.alpha, fit.seed))
    if args.limit:
        jobs = jobs[:args.limit]
    print(f'{len(manifest):,} unique MLP fits. Reusing {len(completed):,}, running {len(jobs):,}.',
          flush=True)
    with path.open('a', newline='') as stream, closing(fit_missing(jobs, args.jobs, fit_run)) as results:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        if not resuming:
            writer.writeheader()
        for done, (fit, row) in enumerate(results, start=1):
            row.update(zip(KEY_FIELDS, fit.key))
            row.update(PLATEAU)
            row.update(trainable_parameters=fit.parameters, adam_warmup_steps=WARMUP_STEPS,
                       adam_warmup_lr=WARMUP_LR, adam_best_mse=manifest[fit])
            writer.writerow(row)
            stream.flush()
            if done % 50 == 0 or done == len(jobs):
                print(f'Completed {len(completed) + done:,}/{len(manifest):,} MLP fits.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, default=REVIEW_RESPONSES_ROOT)
    parser.add_argument('--output-dir', type=Path,
                        default=result_directory(REVIEW_RESPONSES_ROOT, MLP_ADAM_LBFGS_RESULTS))
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--limit', type=int, help='Limit new fits for a partial run')
    args = parser.parse_args()
    if args.jobs < 1 or args.limit is not None and args.limit < 1:
        parser.error('--jobs and --limit must be positive')
    torch.set_num_threads(1)
    run_sweep(args)
