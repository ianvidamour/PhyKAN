#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fit the original Fourier PhyKAN configurations to an L-BFGS loss plateau."""

import argparse
import csv
from collections import defaultdict, deque
from contextlib import closing
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from Fourier_1D_KAN_test import fit_missing, fourier_data as data_1d
from Fourier_ND_benchmark import DESIGN_SEED, KAN_LAYERS, N_HARMONICS, N_POINTS, fourier_data as data_nd
from Fourier_result_paths import (KAN_ADAM_LBFGS_RESULTS, KAN_LBFGS_RESULTS,
                                  REVIEW_RESPONSES_ROOT, result_directory)
from PhyKAN_Util_lbfgs import PhyKAN_LBFGS
from PhyKAN_Util_v2 import PhyKAN_v2


SOURCES = {
    '1d_shallow': 'Fourier_1D_KAN_results_12x12',
    '1d_hidden': 'Fourier_1D_KAN_hidden_results_12x10',
    'nd_depth_bias': 'Fourier_ND_KAN_bias_3hidden_results',
    'nd_width': 'Fourier_ND_KAN_width_results',
}
SETTINGS = ('dimensions', 'hidden_nodes', 'filters_per_layer', 'node_biases', 'alpha')
POLICY = ('plateau_calls', 'plateau_atol', 'plateau_rtol')
RUN_FIELDS = ('family', *SETTINGS, 'seed', 'trainable_parameters', *POLICY,
              'initial_mse', 'best_mse', 'final_mse', 'adam_best_mse',
              'optimizer_calls', 'closure_evaluations', 'worker_seconds',
              'plateau_improvement', 'gradient_inf_norm', 'stop_reason')
WARMUP_LR = 0.01
WARMUP_FIELDS = ('adam_warmup_steps', 'adam_warmup_lr', 'warmup_mse', 'total_gradient_evaluations',
                 'cold_lbfgs_best_mse', 'cold_lbfgs_closure_evaluations')


@dataclass(frozen=True)
class Fit:
    dimensions: int
    hidden_nodes: int
    filters: tuple
    node_biases: bool
    alpha: float
    seed: int

    @property
    def shape(self):
        return [self.dimensions, *([self.hidden_nodes] * (len(self.filters) - 1)), 1]

    @property
    def parameters(self):
        return sum(3 * n_in * n_out * count + self.node_biases * n_out
                   for n_in, n_out, count in zip(self.shape, self.shape[1:], self.filters))

    @property
    def setting(self):
        return (self.dimensions, self.hidden_nodes, '/'.join(map(str, self.filters)),
                int(self.node_biases), self.alpha)


def fit_from_source(family, row):
    alpha, seed = float(row['alpha']), int(row['seed'])
    if int(row['n_points']) != N_POINTS or float(row['learning_rate']) != 0.01:
        raise ValueError(f'Unexpected Adam protocol in {family}.')
    if family.startswith('1d_'):
        layers = 1 if family == '1d_shallow' else 2
        total = int(row['filters'])
        if total % layers or (layers == 2 and int(row['layers']) != layers):
            raise ValueError(f'Invalid 1D filter allocation in {family}.')
        return Fit(1, 1, (total // layers,) * layers, False, alpha, seed)
    if int(row['n_harmonics']) != N_HARMONICS or int(row['sobol_seed']) != DESIGN_SEED:
        raise ValueError(f'Unexpected Fourier targets in {family}.')
    dim = int(row['dimensions'])
    if family == 'nd_width':
        fit = Fit(dim, int(row['hidden_nodes']), (int(row['filters_per_edge']),) * 3,
                  False, alpha, seed)
        expected_params = int(row['trainable_parameters'])
    else:
        model = row['model']
        layers = KAN_LAYERS[model.removesuffix('_bias')]
        fields = ('first_edge_filters', 'second_edge_filters', 'third_edge_filters', 'fourth_edge_filters')
        counts = tuple(int(row[name]) for name in fields[:layers])
        fit = Fit(dim, 1, counts, model.endswith('_bias'), alpha, seed)
        expected_params = int(row['actual_parameters'])
    if fit.parameters != expected_params:
        raise ValueError(f'Unexpected parameter count in {family} for {fit}.')
    return fit


def load_manifest(source_dir):
    manifest = {}
    for family, directory in SOURCES.items():
        folder = result_directory(source_dir, directory)
        path = folder / 'runs.csv'
        with path.open(newline='') as stream:
            for row in csv.DictReader(stream):
                fit = fit_from_source(family, row)
                error = float(row['fit_mse'])
                if not np.isfinite(error) or error < 0:
                    raise ValueError(f'Invalid Adam MSE in {path} for {fit}.')
                families, best = manifest.get(fit, (set(), float('inf')))
                families.add(family)
                manifest[fit] = families, min(best, error)
    return manifest


def make_model(fit):
    folder = Path(__file__).resolve().parent
    low = np.load(folder / 'LowFilterVals.npy')
    high = np.load(folder / 'HighFilterVals.npy')
    torch.manual_seed(fit.seed)
    return PhyKAN_LBFGS(fit.shape, fit.filters, low, high, filter_alpha=3.65, filter_beta=1.9,
                        encode_alpha=3.65, encode_beta=1.9, normalised_input=True,
                        node_biases=fit.node_biases)


def lbfgs_plateau(loss_fn, take_step, parameters, best, *, plateau_calls, plateau_atol,
                  plateau_rtol, gradient_tolerance, label, on_improvement=None,
                  verification_calls=0, max_optimizer_calls=None):
    """Track best loss and optionally check a longer plateau on the same optimiser state."""
    history = deque([best], maxlen=max(plateau_calls, verification_calls) + 1)
    first_plateau_calls = None
    first_plateau_mse = None
    verified = False
    optimizer_calls = 0
    closure_evaluations = 0
    while True:
        closure_evaluations += take_step()
        optimizer_calls += 1
        with torch.no_grad():
            current_mse = loss_fn().item()
        if not np.isfinite(current_mse):
            raise RuntimeError(
                f'Non-finite MSE for {label} after {optimizer_calls} L-BFGS calls.'
            )
        if current_mse < best:
            best = current_mse
            if on_improvement is not None:
                on_improvement()
        history.append(best)
        previous_best = history[-plateau_calls - 1] if len(history) > plateau_calls else history[0]
        improvement = previous_best - best
        threshold = max(plateau_atol, plateau_rtol * previous_best)
        if first_plateau_calls is None and optimizer_calls >= plateau_calls and improvement <= threshold:
            first_plateau_calls, first_plateau_mse = optimizer_calls, best

        # Let the same optimiser continue after its first plateau, with its history intact.
        if first_plateau_calls is not None and optimizer_calls - first_plateau_calls >= verification_calls:
            window_start = history[-verification_calls - 1] if verification_calls else previous_best
            verified = window_start - best <= max(plateau_atol, plateau_rtol * window_start)
            if verified:
                break
        if max_optimizer_calls is not None and optimizer_calls >= max_optimizer_calls:
            break
    gradients = torch.autograd.grad(loss_fn(), parameters)
    gradient_norm = max(grad.abs().max().item() for grad in gradients)
    if not np.isfinite(gradient_norm):
        raise RuntimeError(f'Non-finite final gradient for {label}.')
    stop_reason = 'optimizer_budget'
    if verified:
        stop_reason = 'gradient_tolerance' if gradient_norm <= gradient_tolerance else 'loss_plateau'
    result = {
        'best_mse': best, 'final_mse': current_mse, 'optimizer_calls': optimizer_calls,
        'closure_evaluations': closure_evaluations, 'plateau_improvement': improvement,
        'gradient_inf_norm': gradient_norm,
        'stop_reason': stop_reason,
    }
    if verification_calls:
        verified_window = len(history) > verification_calls
        result.update(first_plateau_calls=first_plateau_calls, first_plateau_mse=first_plateau_mse,
                      verification_improvement=history[-verification_calls - 1] - best if verified_window else None)
    return result


def fit_to_plateau(fit, *, plateau_calls, plateau_atol, plateau_rtol, warmup_steps=0,
                   data=None, on_improvement=None, verification_calls=0, max_optimizer_calls=None):
    if data is None:
        data = (
            data_1d(fit.alpha, fit.seed)
            if fit.dimensions == 1
            else data_nd(fit.dimensions, fit.alpha, fit.seed)
        )
    inputs, targets = data
    model = make_model(fit)
    if sum(param.numel() for param in model.parameters() if param.requires_grad) != fit.parameters:
        raise ValueError(f'Unexpected trainable parameter count for {fit}.')
    def loss_fn():
        return model.lossfn(model(inputs)[-1], targets)

    def take_step():
        model.train(inputs, targets, penalty=False, stability_penalty=False)
        return model.last_closure_evals

    with torch.no_grad():
        initial_mse = loss_fn().item()
    best = initial_mse
    capture = (
        None
        if on_improvement is None
        else lambda: on_improvement(model)
    )
    if capture is not None:
        capture()
    started = perf_counter()
    if warmup_steps:
        lbfgs_optimizer = model.filter_optim
        model.filter_optim = torch.optim.Adam(model.parameters(), lr=WARMUP_LR)
        for _ in range(warmup_steps):
            PhyKAN_v2.train(
                model,
                inputs,
                targets,
                penalty=False,
                stability_penalty=False,
            )
        model.filter_optim = lbfgs_optimizer
        with torch.no_grad():
            warmup_mse = loss_fn().item()
        if not np.isfinite(warmup_mse):
            raise RuntimeError(f'Non-finite MSE after the Adam warm-up for {fit}.')
        if warmup_mse < best:
            best = warmup_mse
            if capture is not None:
                capture()
    tolerance = model.filter_optim.param_groups[0]['tolerance_grad']
    result = lbfgs_plateau(loss_fn, take_step, tuple(model.parameters()), best,
                           plateau_calls=plateau_calls, plateau_atol=plateau_atol,
                           plateau_rtol=plateau_rtol, gradient_tolerance=tolerance,
                           label=fit, on_improvement=capture, verification_calls=verification_calls,
                           max_optimizer_calls=max_optimizer_calls)
    result.update(initial_mse=initial_mse, worker_seconds=perf_counter() - started)
    if warmup_steps:
        result.update(adam_warmup_steps=warmup_steps, adam_warmup_lr=WARMUP_LR,
                      warmup_mse=warmup_mse,
                      total_gradient_evaluations=result['closure_evaluations'] + warmup_steps)
    return fit, result


def read_completed(path, manifest, policy, *, warmup_steps=0, cold=None):
    completed = {}
    fields = (*RUN_FIELDS, *WARMUP_FIELDS) if warmup_steps else RUN_FIELDS
    with path.open(newline='') as stream:
        rows = csv.DictReader(stream)
        if tuple(rows.fieldnames or ()) != fields:
            raise ValueError(f'Unexpected result columns in {path}.')
        for row in rows:
            fit = Fit(int(row['dimensions']), int(row['hidden_nodes']),
                      tuple(map(int, row['filters_per_layer'].split('/'))), bool(int(row['node_biases'])),
                      float(row['alpha']), int(row['seed']))
            settings = (int(row['plateau_calls']), float(row['plateau_atol']), float(row['plateau_rtol']))
            if fit in completed or fit not in manifest or settings != policy:
                raise ValueError(f'Duplicate fit or incompatible sweep in {path} for {fit}.')
            families, baseline_adam_mse = manifest[fit]
            if (row['family'] != '/'.join(sorted(families))
                    or float(row['adam_best_mse']) != baseline_adam_mse
                    or int(row['trainable_parameters']) != fit.parameters):
                raise ValueError(f'Source manifest changed for {fit}.')
            if warmup_steps and (
                    int(row['adam_warmup_steps']) != warmup_steps
                    or float(row['adam_warmup_lr']) != WARMUP_LR
                    or float(row['cold_lbfgs_best_mse']) != float(cold[fit]['best_mse'])
                    or int(row['cold_lbfgs_closure_evaluations']) != int(cold[fit]['closure_evaluations'])):
                raise ValueError(f'Warm-up settings or cold-start reference changed for {fit}.')
            completed[fit] = row
    return completed


def write_summary(path, completed, *, warmup_steps=0):
    groups = defaultdict(list)
    for fit, row in completed.items():
        groups[row['family'], *fit.setting, fit.parameters].append(row)
    with path.open('w', newline='') as stream:
        rows = csv.writer(stream)
        fields = ('family', *SETTINGS, 'trainable_parameters', 'n_seeds',
                  'lbfgs_best_mse_mean', 'lbfgs_best_mse_sd', 'adam_best_mse_mean',
                  'lbfgs_better_seeds', 'closure_evaluations_median', 'worker_seconds_median',
                  'gradient_tolerance_seeds')
        if warmup_steps:
            fields += ('cold_lbfgs_best_mse_mean', 'warmup_better_seeds',
                       'total_gradient_evaluations_median', 'cold_lbfgs_closure_evaluations_median')
        rows.writerow(fields)
        for group, runs in sorted(groups.items()):
            lbfgs = np.array([float(run['best_mse']) for run in runs])
            adam = np.array([float(run['adam_best_mse']) for run in runs])
            values = [*group, len(runs), lbfgs.mean(), lbfgs.std(ddof=1) if len(runs) > 1 else '',
                      adam.mean(), (lbfgs < adam).sum(),
                      np.median([int(run['closure_evaluations']) for run in runs]),
                      np.median([float(run['worker_seconds']) for run in runs]),
                      sum(run['stop_reason'] == 'gradient_tolerance' for run in runs)]
            if warmup_steps:
                cold = np.array([float(run['cold_lbfgs_best_mse']) for run in runs])
                values.extend((cold.mean(), (lbfgs < cold).sum(),
                               np.median([int(run['total_gradient_evaluations']) for run in runs]),
                               np.median([int(run['cold_lbfgs_closure_evaluations']) for run in runs])))
            rows.writerow(values)


def run_sweep(args):
    manifest = load_manifest(args.source_dir)
    if not manifest:
        raise ValueError('No fits found in the source results.')
    policy = (args.plateau_calls, args.plateau_atol, args.plateau_rtol)
    path = args.output_dir / 'runs.csv'
    warmup_steps = args.adam_warmup
    cold = {}
    if warmup_steps:
        cold_path = result_directory(args.source_dir, KAN_LBFGS_RESULTS) / 'runs.csv'
        if path.resolve() == cold_path.resolve():
            raise ValueError('Use a separate output directory for the Adam warm-up run.')
        cold = read_completed(cold_path, manifest, policy)
        if cold.keys() != manifest.keys():
            raise ValueError('The cold-start reference must contain every matching fit.')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    resuming = path.exists() and path.stat().st_size > 0
    completed = (read_completed(path, manifest, policy, warmup_steps=warmup_steps, cold=cold)
                 if resuming else {})
    remaining = sorted(manifest.keys() - completed.keys(),
                       key=lambda fit: (-fit.parameters, fit.dimensions, fit.alpha, fit.seed))
    if args.limit is not None:
        remaining = remaining[:args.limit]
    print(f'{len(manifest):,} unique fits. Reusing {len(completed):,}, running {len(remaining):,}.',
          flush=True)
    worker = partial(fit_to_plateau, warmup_steps=warmup_steps, **dict(zip(POLICY, policy)))
    with path.open('a', newline='') as stream, closing(fit_missing(remaining, args.jobs, worker)) as results:
        fields = (*RUN_FIELDS, *WARMUP_FIELDS) if warmup_steps else RUN_FIELDS
        writer = csv.DictWriter(stream, fieldnames=fields)
        if not resuming:
            writer.writeheader()
        for done, (fit, result) in enumerate(results, start=1):
            families, baseline_adam_mse = manifest[fit]
            result.update(family='/'.join(sorted(families)), seed=fit.seed,
                          trainable_parameters=fit.parameters,
                          adam_best_mse=baseline_adam_mse)
            result.update(zip(SETTINGS, fit.setting))
            result.update(zip(POLICY, policy))
            if warmup_steps:
                result.update(cold_lbfgs_best_mse=float(cold[fit]['best_mse']),
                              cold_lbfgs_closure_evaluations=int(cold[fit]['closure_evaluations']))
            writer.writerow(result)
            stream.flush()
            completed[fit] = result
            if done % 25 == 0 or done == len(remaining):
                print(f'Completed {len(completed):,}/{len(manifest):,} total fits.', flush=True)
    if len(completed) == len(manifest):
        write_summary(args.output_dir / 'summary.csv', completed, warmup_steps=warmup_steps)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--source-dir', type=Path, default=REVIEW_RESPONSES_ROOT,
                        help='Root of the Adam result folders')
    parser.add_argument('--output-dir', type=Path,
                        help='Directory for resumable fit and summary CSVs')
    parser.add_argument('--jobs', type=int, default=1, help='Parallel CPU workers')
    parser.add_argument('--plateau-calls', type=int, default=5, help='Number of calls in the loss plateau window')
    parser.add_argument('--plateau-atol', type=float, default=1e-9, help='Absolute plateau tolerance')
    parser.add_argument('--plateau-rtol', type=float, default=1e-6, help='Relative plateau tolerance')
    parser.add_argument('--limit', type=int, help='Limit new fits for a partial run')
    parser.add_argument('--adam-warmup', type=int, default=0,
                        help='Full-batch Adam steps before starting L-BFGS')
    args = parser.parse_args()
    if min(args.jobs, args.plateau_calls) < 1 or (args.limit is not None and args.limit < 1):
        parser.error('--jobs, --plateau-calls and --limit must be positive')
    if args.adam_warmup < 0:
        parser.error('--adam-warmup must be non-negative')
    tolerances = (args.plateau_atol, args.plateau_rtol)
    if not np.isfinite(tolerances).all() or min(tolerances) < 0 or max(tolerances) == 0:
        parser.error('Plateau tolerances must be non-negative, finite and include a positive value')
    if args.output_dir is None:
        name = KAN_ADAM_LBFGS_RESULTS if args.adam_warmup else KAN_LBFGS_RESULTS
        args.output_dir = result_directory(REVIEW_RESPONSES_ROOT, name)
    torch.set_num_threads(1)
    run_sweep(args)
