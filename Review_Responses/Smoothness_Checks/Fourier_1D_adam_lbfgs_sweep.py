#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fit the clean 1D Fourier models with Adam and verify their L-BFGS loss plateaus."""

import argparse
import csv
from collections import defaultdict
from contextlib import closing
from fcntl import LOCK_EX, LOCK_NB, flock
from functools import partial
from pathlib import Path
from statistics import median

import torch

from Fourier_1D_KAN_test import fit_missing
from Fourier_KAN_lbfgs_sweep import (Fit as KANFit, fit_to_plateau, load_manifest as load_kan_manifest,
                                    read_completed)
from Fourier_MLP_lbfgs_sweep import (PLATEAU, WARMUP_LR, WARMUP_STEPS, fit_run as fit_mlp,
                                    load_manifest as load_mlp_manifest, read_results)
from Fourier_result_paths import (KAN_ADAM_LBFGS_RESULTS, KAN_LBFGS_RESULTS, MLP_ADAM_LBFGS_RESULTS,
                                  REVIEW_RESPONSES_ROOT, result_directory)


OUTPUT = 'Fourier_1D_adam_lbfgs_results'
SETTING = ('model', 'trainable_parameters', 'alpha', 'seed')
PROTOCOL = dict(adam_warmup_steps=WARMUP_STEPS, adam_warmup_lr=WARMUP_LR, **PLATEAU)
METRICS = ('initial_mse', 'warmup_mse', 'first_plateau_mse', 'first_plateau_calls',
           'best_mse', 'final_mse', 'optimizer_calls', 'closure_evaluations',
           'total_gradient_evaluations', 'worker_seconds', 'plateau_improvement',
           'verification_improvement', 'gradient_inf_norm', 'stop_reason')
FIELDS = (*SETTING, *PROTOCOL, 'verification_calls', 'max_optimizer_calls',
          'adam_best_mse', 'cached_hybrid_best_mse', *METRICS)


def load_cases(root):
    kan_manifest = load_kan_manifest(root)
    policy = tuple(PLATEAU.values())
    cold = read_completed(result_directory(root, KAN_LBFGS_RESULTS) / 'runs.csv', kan_manifest, policy)
    kan = read_completed(result_directory(root, KAN_ADAM_LBFGS_RESULTS) / 'runs.csv', kan_manifest,
                         policy, warmup_steps=WARMUP_STEPS, cold=cold)
    mlp_manifest = load_mlp_manifest(root)
    mlp = read_results(result_directory(root, MLP_ADAM_LBFGS_RESULTS) / 'runs.csv', mlp_manifest)

    cases = {}
    for manifest, cached_fits in ((kan_manifest, kan), (mlp_manifest, mlp)):
        for fit in manifest:
            if fit.dimensions != 1:
                continue
            if isinstance(fit, KANFit):
                model = 'kan_shallow' if len(fit.filters) == 1 else 'kan_hidden'
            else:
                model = fit.model
            key = (model, fit.parameters, fit.alpha, fit.seed)
            if key in cases:
                raise ValueError(f'Duplicate 1D Fourier fit: {key}.')
            cached = cached_fits[fit]
            cases[key] = fit, dict(adam_best_mse=float(cached['adam_best_mse']),
                                   cached_hybrid_best_mse=float(cached['best_mse']))
    return cases


def run_fit(job, *, verification_calls, max_optimizer_calls):
    key, fit, reference = job
    options = dict(verification_calls=verification_calls, max_optimizer_calls=max_optimizer_calls)
    if isinstance(fit, KANFit):
        _, metrics = fit_to_plateau(fit, warmup_steps=WARMUP_STEPS, **PLATEAU, **options)
    else:
        _, metrics = fit_mlp(fit, **options)
    return dict(zip(SETTING, key), **PROTOCOL, **options, **reference,
                **{name: metrics[name] for name in METRICS})


def read_result_rows(stream, cases, protocol):
    completed = {}
    rows = csv.DictReader(stream)
    if rows.fieldnames is None:
        return completed
    if tuple(rows.fieldnames) != FIELDS:
        raise ValueError(f'Unexpected result columns in {stream.name}.')
    for row in rows:
        key = (row['model'], int(row['trainable_parameters']), float(row['alpha']), int(row['seed']))
        if (key in completed or key not in cases
                or any(float(row[name]) != value for name, value in (protocol | cases[key][1]).items())):
            raise ValueError(f'Incompatible or duplicate fit in {stream.name}: {key}.')
        completed[key] = row
    return completed


def write_summary(path, completed):
    groups = defaultdict(list)
    for (model, parameters, alpha, _), row in completed.items():
        groups[model, parameters, alpha].append(row)
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow((*SETTING[:-1], 'n_seeds', 'adam_mse_median', 'hybrid_mse_median',
                         'gradient_tolerance_seeds', 'loss_plateau_seeds', 'budget_limit_seeds',
                         'improved_after_first_plateau_seeds'))
        for setting, rows in sorted(groups.items()):
            improved = 0
            for row in rows:
                if row['first_plateau_mse'] not in (None, ''):
                    first_mse = float(row['first_plateau_mse'])
                    threshold = max(PLATEAU['plateau_atol'], PLATEAU['plateau_rtol'] * first_mse)
                    improved += first_mse - float(row['best_mse']) > threshold
            writer.writerow((*setting, len(rows), median(float(row['adam_best_mse']) for row in rows),
                             median(float(row['best_mse']) for row in rows),
                             sum(row['stop_reason'] == 'gradient_tolerance' for row in rows),
                             sum(row['stop_reason'] == 'loss_plateau' for row in rows),
                             sum(row['stop_reason'] == 'optimizer_budget' for row in rows), improved))


def run_sweep(args):
    cases = load_cases(args.source_dir)
    options = dict(verification_calls=args.verification_calls, max_optimizer_calls=args.max_optimizer_calls)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / 'runs.csv'
    worker = partial(run_fit, **options)
    with path.open('a+', newline='') as stream:
        try:
            flock(stream, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f'Another sweep is writing {path}.')
        stream.seek(0)
        completed = read_result_rows(stream, cases, PROTOCOL | options)
        keys = sorted(cases.keys() - completed.keys(), key=lambda key: (-key[1], key[0], key[2], key[3]))
        jobs = [(key, *cases[key]) for key in keys[:args.limit]]
        print(f'{len(cases):,} fits. Reusing {len(completed):,}, running {len(jobs):,}.', flush=True)
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        stream.seek(0, 2)
        if not stream.tell():
            writer.writeheader()
        with closing(fit_missing(jobs, args.jobs, worker)) as results:
            for done, row in enumerate(results, start=1):
                writer.writerow(row)
                stream.flush()
                completed[tuple(row[name] for name in SETTING)] = row
                if done % 250 == 0 or done == len(jobs):
                    print(f'Completed {len(completed):,}/{len(cases):,} fits.', flush=True)
        write_summary(args.output_dir / 'summary.csv', completed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, default=REVIEW_RESPONSES_ROOT)
    parser.add_argument('--output-dir', type=Path,
                        default=result_directory(REVIEW_RESPONSES_ROOT, OUTPUT))
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--limit', type=int, help='Limit new fits for a partial run')
    parser.add_argument('--verification-calls', type=int, default=20)
    parser.add_argument('--max-optimizer-calls', type=int, default=400)
    args = parser.parse_args()
    if (args.jobs < 1 or (args.limit is not None and args.limit < 1)
            or args.verification_calls <= PLATEAU['plateau_calls']
            or args.max_optimizer_calls < args.verification_calls + PLATEAU['plateau_calls']):
        parser.error('Use positive jobs and limit, more than five verification calls, '
                     'and a budget of at least the plateau window plus verification calls.')
    torch.set_num_threads(1)
    run_sweep(args)
