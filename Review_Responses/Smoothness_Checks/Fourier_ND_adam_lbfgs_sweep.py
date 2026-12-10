#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Extend the clean ND Fourier studies with the full 1D smoothness grid.

The depth and single-hidden-layer studies use the existing two budgets per
dimension, with PhyKAN node biases off. The width study fixes two hidden
layers and varies their common width and the number of filters on every
edge. All studies pair target and initialisation seeds across architectures
and report in-sample errors on the original Sobol design.
"""

import argparse
import csv
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from fcntl import LOCK_EX, LOCK_NB, flock
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean, median, stdev

import torch

from Fourier_1D_KAN_test import fit_missing
from Fourier_KAN_lbfgs_sweep import Fit as KANFit
from Fourier_KAN_lbfgs_sweep import fit_to_plateau, load_manifest as load_kan_manifest, read_completed
from Fourier_MLP_lbfgs_sweep import Fit as MLPFit
from Fourier_MLP_lbfgs_sweep import PLATEAU, WARMUP_LR, WARMUP_STEPS
from Fourier_MLP_lbfgs_sweep import fit_run as fit_mlp
from Fourier_MLP_lbfgs_sweep import load_manifest as load_mlp_manifest, read_results
from Fourier_ND_benchmark import BUDGETS, DESIGN_SEED, KAN_LAYERS, N_HARMONICS, N_POINTS, model_widths
from Fourier_result_paths import (KAN_ADAM_LBFGS_RESULTS, KAN_LBFGS_RESULTS,
                                  MLP_ADAM_LBFGS_RESULTS, REVIEW_RESPONSES_ROOT, result_directory)


ALPHAS = (1, 1.125, 1.25, 1.375, 1.5, 1.75, 2, 2.25, 2.5, 3, 3.5, 4)
SEEDS = (0, 1, 2)
DEPTH_MODELS = ('kan_shallow', 'kan_hidden', 'silu', 'silu_2', 'sigmoid', 'sigmoid_2')
SINGLE_HIDDEN_MODELS = ('kan_hidden_wide', 'sigmoid', 'silu', 'relu')
WIDTHS = (3, 4)
FILTERS_PER_EDGE = (2, 3, 4, 5, 6)
OUTPUTS = {'depth': 'Fourier_ND_depth_adam_lbfgs_results',
           'width': 'Fourier_ND_KAN_capacity_adam_lbfgs_results',
           'single_hidden': 'Fourier_ND_single_hidden_adam_lbfgs_results',
           '5d_layout': 'Fourier_5D_KAN_210_layout_results'}
SETTING_FIELDS = ('dimensions', 'nominal_parameters', 'model', 'hidden_widths',
                  'filters_per_layer', 'trainable_parameters', 'alpha')
PROTOCOL = dict(noise_std=0, n_points=N_POINTS, n_harmonics=N_HARMONICS, sobol_seed=DESIGN_SEED,
                adam_warmup_steps=WARMUP_STEPS, adam_warmup_lr=WARMUP_LR, **PLATEAU)
MEASURES = ('initial_mse', 'warmup_mse', 'best_mse', 'final_mse', 'optimizer_calls',
            'closure_evaluations', 'total_gradient_evaluations', 'worker_seconds',
            'plateau_improvement', 'gradient_inf_norm', 'stop_reason')
RUN_FIELDS = (*SETTING_FIELDS, 'seed', *PROTOCOL, *MEASURES, 'source')


@dataclass(frozen=True)
class Case:
    model: str
    budget: int
    fit: KANFit | MLPFit

    @property
    def settings(self):
        if isinstance(self.fit, KANFit):
            hidden_widths = self.fit.shape[1:-1]
            filters = self.fit.filters
        else:
            layout = model_widths(self.fit.dimensions, self.budget, self.model)
            hidden_widths = tuple(width for width in (layout.hidden_units, layout.second_hidden_units)
                                  if width)
            filters = ()
        return (self.fit.dimensions, self.budget, self.model, '/'.join(map(str, hidden_widths)),
                '/'.join(map(str, filters)), self.fit.parameters, float(self.fit.alpha))

    @property
    def metadata(self):
        return dict(zip(SETTING_FIELDS, self.settings), seed=self.fit.seed, **PROTOCOL)


def depth_cases():
    for dimensions, budgets in BUDGETS.items():
        for budget, model, alpha, seed in product(budgets, DEPTH_MODELS, ALPHAS, SEEDS):
            if model in KAN_LAYERS:
                layout = model_widths(dimensions, budget, model)
                filters = (layout.first_edge_filters, layout.second_edge_filters)[:KAN_LAYERS[model]]
                fit = KANFit(dimensions, 1, filters, False, alpha, seed)
            else:
                fit = MLPFit(dimensions, budget, model, alpha, seed)
            yield Case(model, budget, fit)


def width_cases():
    for dimensions, width, filters, alpha, seed in product(BUDGETS, WIDTHS, FILTERS_PER_EDGE,
                                                          ALPHAS, SEEDS):
        fit = KANFit(dimensions, width, (filters,) * 3, False, alpha, seed)
        yield Case('kan_hidden_2', fit.parameters, fit)


def one_hidden_layouts(dimensions, budget, *, min_width=1):
    """Yield bias-free widths and layerwise filters per edge at an exact budget."""
    if budget % 3:
        raise ValueError('A bias-free PhyKAN uses three trainable parameters per filter.')
    total_filters = budget // 3
    for width in range(min_width, total_filters // (dimensions + 1) + 1):
        filters_per_node, remainder = divmod(total_filters, width)
        if remainder:
            continue
        for input_filters in range(1, (filters_per_node - 1) // dimensions + 1):
            output_filters = filters_per_node - dimensions * input_filters
            yield width, (input_filters, output_filters)


def balanced_kan_layout(dimensions, budget):
    """Find a multi-node exact-budget layout, favouring similar filters per edge."""
    layouts = list(one_hidden_layouts(dimensions, budget, min_width=2))
    if not layouts:
        raise ValueError(f'No multi-node PhyKAN layout for {dimensions}D at budget {budget}.')
    return min(layouts, key=lambda layout: (abs(layout[1][0] - layout[1][1]), -layout[0]))


def single_hidden_cases():
    for dimensions, budgets in BUDGETS.items():
        base_budget = min(budgets)
        base_width, filters = balanced_kan_layout(dimensions, base_budget)
        for budget, model, alpha, seed in product(budgets, SINGLE_HIDDEN_MODELS, ALPHAS, SEEDS):
            if model == 'kan_hidden_wide':
                # Increase width with the budget while keeping the filters per edge fixed.
                width = base_width * (budget // base_budget)
                fit = KANFit(dimensions, width, filters, False, alpha, seed)
            else:
                fit = MLPFit(dimensions, budget, model, alpha, seed)
                if budget % (dimensions + 2):
                    raise ValueError(f'No exact MLP width for {dimensions}D at budget {budget}.')
            if fit.parameters != budget:
                raise ValueError(f'Expected {budget} trainable parameters for {fit}.')
            yield Case(model, budget, fit)


def five_dimensional_layout_cases():
    dimensions, budget = 5, 210
    for (width, filters), alpha, seed in product(one_hidden_layouts(dimensions, budget), ALPHAS, SEEDS):
        fit = KANFit(dimensions, width, filters, False, alpha, seed)
        yield Case('kan_hidden', budget, fit)


STUDIES = {'depth': depth_cases, 'width': width_cases, 'single_hidden': single_hidden_cases,
           '5d_layout': five_dimensional_layout_cases}


def fit_case(case):
    if isinstance(case.fit, KANFit):
        _, metrics = fit_to_plateau(case.fit, warmup_steps=WARMUP_STEPS, **PLATEAU)
    else:
        _, metrics = fit_mlp(case.fit)
    return case, metrics


def load_mlp_cache(root):
    manifest = load_mlp_manifest(root)
    return read_results(result_directory(root, MLP_ADAM_LBFGS_RESULTS) / 'runs.csv', manifest)


def load_cached(study, root):
    if study == '5d_layout':
        cached = {}
        for source in ('depth', 'single_hidden'):
            path = result_directory(root, OUTPUTS[source]) / 'runs.csv'
            if path.is_file():
                completed = read_saved_cases(path, STUDIES[source]())
                for case, row in completed.items():
                    if isinstance(case.fit, KANFit):
                        cached[case.fit] = row
        return cached

    if study == 'single_hidden':
        cached = load_mlp_cache(root)
        depth_path = result_directory(root, OUTPUTS['depth']) / 'runs.csv'
        if depth_path.is_file():
            completed = read_saved_cases(depth_path, depth_cases())
            for case, row in completed.items():
                if isinstance(case.fit, MLPFit):
                    cached[case.fit] = row
        return cached

    kan_manifest = load_kan_manifest(root)
    cold = read_completed(result_directory(root, KAN_LBFGS_RESULTS) / 'runs.csv',
                          kan_manifest, tuple(PLATEAU.values()))
    cached = read_completed(result_directory(root, KAN_ADAM_LBFGS_RESULTS) / 'runs.csv',
                            kan_manifest, tuple(PLATEAU.values()),
                            warmup_steps=WARMUP_STEPS, cold=cold)
    if study == 'depth':
        cached.update(load_mlp_cache(root))
    return cached


def case_index(cases):
    return {tuple(map(str, (*case.settings, case.fit.seed))): case for case in cases}


def read_saved_cases(path, cases):
    with path.open(newline='') as stream:
        return read_runs(stream, case_index(cases))


def read_runs(stream, expected):
    rows = csv.DictReader(stream)
    if rows.fieldnames is None:
        return {}
    if tuple(rows.fieldnames) != RUN_FIELDS:
        raise ValueError(f'Unexpected result columns in {stream.name}.')
    completed = {}
    for row in rows:
        key = tuple(row[name] for name in (*SETTING_FIELDS, 'seed'))
        case = expected.get(key)
        if (case is None or case in completed
                or any(float(row[name]) != value for name, value in PROTOCOL.items())):
            raise ValueError(f'Incompatible or duplicate fit in {stream.name}: {key}.')
        validate_metrics(row)
        completed[case] = row
    return completed


def validate_metrics(row):
    if any(not isfinite(float(row[name])) or float(row[name]) < 0 for name in MEASURES[:-1]):
        raise ValueError('Expected finite, non-negative fit diagnostics.')
    if int(row['total_gradient_evaluations']) != WARMUP_STEPS + int(row['closure_evaluations']):
        raise ValueError('Gradient evaluation count does not match the warm-up and closure counts.')


def write_summary(path, completed):
    groups = defaultdict(list)
    for case, row in completed.items():
        groups[case.settings].append(row)
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow((*SETTING_FIELDS, 'n_seeds', 'best_mse_mean', 'best_mse_sd',
                         'best_mse_median', 'final_mse_mean', 'total_gradient_evaluations_median'))
        for settings, rows in sorted(groups.items()):
            best = [float(row['best_mse']) for row in rows]
            writer.writerow((*settings, len(rows), mean(best), stdev(best) if len(rows) > 1 else '',
                             median(best), mean(float(row['final_mse']) for row in rows),
                             median(int(row['total_gradient_evaluations']) for row in rows)))
    temporary.replace(path)


def run_sweep(args):
    cases = list(STUDIES[args.study]())
    expected = case_index(cases)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / 'runs.csv'
    with path.open('a+', newline='') as stream:
        try:
            flock(stream, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f'Another sweep is writing {path}.')
        stream.seek(0)
        completed = read_runs(stream, expected)
        writer = csv.DictWriter(stream, fieldnames=RUN_FIELDS)
        stream.seek(0, 2)
        if not stream.tell():
            writer.writeheader()

        def save(case, metrics, source):
            validate_metrics(metrics)
            row = dict(case.metadata, source=source, **{name: metrics[name] for name in MEASURES})
            writer.writerow(row)
            stream.flush()
            completed[case] = row

        cached = load_cached(args.study, REVIEW_RESPONSES_ROOT) if args.reuse_cached else {}
        imported = 0
        for case in cases:
            if case not in completed and case.fit in cached:
                save(case, cached[case.fit], 'cached')
                imported += 1
        pending = [case for case in cases if case not in completed][:args.limit]
        print(f'{len(cases):,} fits. {len(completed)-imported:,} already saved, '
              f'{imported:,} imported, {len(pending):,} to train.', flush=True)
        with closing(fit_missing(pending, args.jobs, fit_case)) as results:
            for done, (case, metrics) in enumerate(results, start=1):
                save(case, metrics, 'trained')
                if done % 25 == 0 or done == len(pending):
                    print(f'Saved {len(completed):,}/{len(cases):,} fits.', flush=True)
        write_summary(args.output_dir / 'summary.csv', completed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', choices=OUTPUTS, default='depth',
                        help='Choose the depth, capacity, single-hidden-layer or 5D PhyKAN layout study')
    parser.add_argument('--reuse-cached', action='store_true',
                        help='Import exact matching clean hybrid fits from the existing result archives')
    parser.add_argument('--output-dir', type=Path, help='Directory for resumable run and summary CSVs')
    parser.add_argument('--jobs', type=int, default=1, help='Parallel CPU fitting workers')
    parser.add_argument('--limit', type=int, help='Maximum number of new fits to train in this invocation')
    args = parser.parse_args()
    if args.jobs < 1 or (args.limit is not None and args.limit < 1):
        parser.error('--jobs and --limit must be positive')
    if args.output_dir is None:
        args.output_dir = result_directory(REVIEW_RESPONSES_ROOT, OUTPUTS[args.study])
    torch.set_num_threads(1)
    run_sweep(args)
