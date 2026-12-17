#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run matched 1D Fourier Adam fits at 30,000 steps and plot the comparison."""

import argparse
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from Fourier_1D_KAN_hidden_test import fit_run as fit_kan
from Fourier_1D_KAN_test import run_test
from Fourier_1D_MLP_test import fit_run as fit_mlp
from Fourier_result_paths import REVIEW_RESPONSES_ROOT, result_directory
from Plot_Fourier_1D_adam import MODELS, load_checkpoint, plot_comparison, validate_grid


ALPHAS = [1, 1.125, 1.25, 1.375, 1.5, 1.75, 2, 2.25, 2.5, 3, 3.5, 4]
SEEDS = list(range(10))
BUDGETS = [6, 12, 18, 24, 30, 36, 48, 60, 72, 96, 276, 456, 636, 816, 996]
STEPS = [30000]
OUTPUT = 'Fourier_1D_adam_30k_results'
MODEL_RUNS = tuple((model_id, 'kan' if model_id == 'kan_hidden' else model_id)
                   for model_id, *_ in MODELS)


def run_model(output_dir, jobs, *, model_id, model, size_column, sizes, alphas, seeds, steps):
    """Run one model through the existing checkpoint, CSV, and resume workflow."""
    args = SimpleNamespace(
        alphas=alphas, seeds=seeds, steps=steps, lr=.01, jobs=jobs,
        reuse_runs=None, output_dir=output_dir / model_id,
    )
    setattr(args, size_column, sizes)
    if model_id == 'kan_hidden':
        run_test(args, fit_worker=partial(fit_kan, layers=2), size_column='filters',
                 size_label='Total filters across both edges', model_name='[1, 1, 1] PhyKAN',
                 metadata={'layers': '2'})
    else:
        run_test(args, fit_worker=partial(fit_mlp, activation=model), size_column='width',
                 size_label=f'{model.title()} hidden units',
                 model_name=f'Single-hidden-layer {model.title()} MLP',
                 metadata={'activation': model})


def plot_results(results_dir, output_dir, steps):
    results = []
    for model_id, _, _, size_column, *_ in MODELS:
        run_path = results_dir / model_id / 'runs.csv'
        model_results = load_checkpoint(run_path, size_column, steps)
        if model_results[0] != ALPHAS or sorted(model_results[1]) != BUDGETS:
            raise ValueError(f'{run_path}: expected all 12 alphas and 15 parameter budgets at {steps} steps.')
        results.append(model_results)
    validate_grid(results)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = output_dir / f'fit_mse_{steps}_steps.png'
    subtitle = f'Clean 1D Fourier targets · {steps:,} full-batch Adam steps'
    training_note = ('Each fit used 1,280 training points from a unit-variance 100-harmonic target '
                     'and Adam at 0.01.')
    plot_comparison(figure_path, results, subtitle=subtitle, training_note=training_note)
    print(f'Saved {figure_path}')


def smoke_plot_layout(output_dir):
    """Render a synthetic complete grid to check that all 15 panels fit."""
    alphas = ALPHAS
    results = []
    for _ in MODEL_RUNS:
        percentiles = {
            budget: np.tile([1e-3, 2e-3, 3e-3], (len(alphas), 1)).T
            for budget in BUDGETS
        }
        results.append((alphas, percentiles))
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = output_dir / 'layout_smoke.png'
    plot_comparison(plot_path, results, subtitle='Layout smoke test', training_note='Synthetic values.')
    if not plot_path.is_file() or plot_path.stat().st_size == 0:
        raise RuntimeError('15-panel layout smoke test did not create a plot.')


def run_smoke(jobs):
    """Exercise all four fit paths in a disposable two-seed miniature sweep."""
    with TemporaryDirectory(prefix='fourier_1d_adam_30k_smoke_') as temporary_dir:
        root = Path(temporary_dir)
        for (model_id, _, _, size_column, *_), (_, model) in zip(MODELS, MODEL_RUNS):
            units = 2 if size_column == 'filters' else 1
            run_model(root, jobs, model_id=model_id, model=model,
                      size_column=size_column, sizes=[units], alphas=[1.0],
                      seeds=[0, 1], steps=[1, 2])
            run_model(root, jobs, model_id=model_id, model=model,
                      size_column=size_column, sizes=[units], alphas=[1.0],
                      seeds=[0, 1], steps=[1, 2])
        smoke_plot_layout(root / 'plot')
    print('Smoke check passed for four models, two seeds, and two checkpoints.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path,
                        default=result_directory(REVIEW_RESPONSES_ROOT, OUTPUT))
    parser.add_argument('--plot-dir', type=Path)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--models', nargs='+', choices=[row[0] for row in MODEL_RUNS],
                        help='Model ids to run; defaults to all four')
    parser.add_argument('--dry-run', action='store_true', help='Print planned fit counts without writing outputs')
    parser.add_argument('--smoke', action='store_true', help='Run a tiny independent fit in a temporary directory')
    parser.add_argument('--plot', action='store_true', help='Plot completed 30,000-step staged CSVs')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    if args.plot:
        plot_results(args.output_dir, args.plot_dir or args.output_dir, STEPS[0])
        return
    if args.smoke:
        torch.set_num_threads(1)
        run_smoke(args.jobs)
        return
    if args.dry_run:
        fits_per_model = len(ALPHAS) * len(BUDGETS) * len(SEEDS)
        print(f'{fits_per_model:,} fits per model; {fits_per_model * len(MODEL_RUNS):,} total.')
        print(f'Four models; {len(ALPHAS)} alphas; {len(BUDGETS)} budgets; {len(SEEDS)} seeds; {STEPS[0]:,} steps.')
        print(f'Equal budget counts: {BUDGETS}')
        return

    torch.set_num_threads(1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected_models = set(args.models) if args.models else {row[0] for row in MODEL_RUNS}
    for (model_id, _, _, size_column, *_), (_, model) in zip(MODELS, MODEL_RUNS):
        if model_id not in selected_models:
            continue
        run_model(args.output_dir, args.jobs, model_id=model_id, model=model,
                  size_column=size_column, sizes=[budget // 3 for budget in BUDGETS], alphas=ALPHAS,
                  seeds=SEEDS, steps=STEPS)


if __name__ == '__main__':
    main()
