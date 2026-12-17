"""Tune the one-layer MLP and transfer each family's rates across widths."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
from itertools import product
import sys

import torch

from run_broad_learning_rate_sweeps import BROAD_RATES, RESULTS as BROAD_SWEEP
from run_learning_rate_sweep import (
    MIDPOINT_RATE, OUTPUTS, SEEDS, read_result, run_folder, run_job, seed_result, summarise, write_csv,
)


RESULTS = OUTPUTS / 'Learning_Rate_1L_Comparison'
MLP_SWEEP = RESULTS / 'MLP_Grid'
DEFAULT_RATES = (MIDPOINT_RATE, MIDPOINT_RATE)
MLP_WIDTHS = (10, 15, 20)
KAN_WIDTHS = (2, 3, 4)
ONE_LAYER = 1


def read_csv(path):
    with path.open(newline='') as file:
        return list(csv.DictReader(file))


def rate_pair(row):
    return float(row['actor_lr']), float(row['critic_lr'])


def reference_folder(mlp, width, seed):
    if mlp:
        parameters = 6 * width + 1
        return OUTPUTS.parent / 'MLP_Sweep_1L' / f'Parameters={parameters}, Width={width}, Seed={seed}'
    return OUTPUTS / 'Sweep_1L' / f'N={width}, Seed={seed}'


def saved_result(job, sweep_dir, width, mlp):
    folder = run_folder(job, sweep_dir, width=width, depth=ONE_LAYER, mlp=mlp)
    if (folder / 'completed.txt').is_file():
        return read_result(job, folder, width=width, depth=ONE_LAYER, mlp=mlp)
    if (folder / 'numerical_failure.txt').is_file():
        return seed_result(job, folder, evaluation=None)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    torch.set_num_threads(1)

    kan_reference = next(row for row in read_csv(BROAD_SWEEP / 'optimised_settings.csv')
                         if int(row['hidden_layers']) == ONE_LAYER)
    kan_rates = rate_pair(kan_reference)
    kan_anchors = {
        int(row['seed']): row
        for row in read_csv(BROAD_SWEEP / '1L' / 'seed_results.csv') if rate_pair(row) == kan_rates
    }
    assert int(kan_reference['width']) == KAN_WIDTHS[-1] and set(kan_anchors) == set(SEEDS)
    common = {}
    initialisation = {}
    for mlp, widths in ((True, MLP_WIDTHS), (False, KAN_WIDTHS)):
        for width in widths:
            initialisation[mlp, width] = {}
            for seed in SEEDS:
                folder = reference_folder(mlp, width, seed)
                common[mlp, width, seed] = read_result(
                    (*DEFAULT_RATES, seed), folder, width=width, depth=ONE_LAYER, mlp=mlp,
                )
                with (folder / 'training.log').open() as log:
                    initialisation[mlp, width][seed] = log.readline()

    def run_tasks(pool, tasks):
        pending = [
            (mlp, width, job, directory) for mlp, width, job, directory in tasks
            if saved_result(job, directory, width, mlp) is None
        ]
        print(f'Running {len(pending)} of {len(tasks)} scheduled jobs.', flush=True)
        futures = [
            pool.submit(run_job, job, initialisation[mlp, width], directory,
                        width=width, depth=ONE_LAYER, mlp=mlp)
            for mlp, width, job, directory in pending
        ]
        return all([future.result() for future in futures])

    mlp_jobs = [(a, c, seed) for seed in SEEDS for a, c in product(BROAD_RATES, repeat=2)]
    first_tasks = [
        (False, width, (*kan_rates, seed), RESULTS / f'PhyKAN_Transfer_W{width}')
        for seed in SEEDS for width in KAN_WIDTHS[:-1] if kan_rates != DEFAULT_RATES
    ] + [
        (True, MLP_WIDTHS[-1], job, MLP_SWEEP)
        for job in mlp_jobs if job[:2] != DEFAULT_RATES
    ]
    if args.dry_run:
        complete = sum(saved_result(job, directory, width, mlp) is not None
                       for mlp, width, job, directory in first_tasks)
        print(f'{complete}/{len(first_tasks)} new grid and PhyKAN transfer jobs verified.')
        return 0

    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / 'sweep.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('the one-layer comparison is already running')

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            if not run_tasks(pool, first_tasks):
                return 1
            mlp_grid = [
                common[True, MLP_WIDTHS[-1], job[2]] if job[:2] == DEFAULT_RATES
                else saved_result(job, MLP_SWEEP, MLP_WIDTHS[-1], True)
                for job in mlp_jobs
            ]
            assert all(row is not None for row in mlp_grid)
            summarise(mlp_grid, MLP_SWEEP, BROAD_RATES)
            mlp_reference = max(read_csv(MLP_SWEEP / 'grid_summary.csv'), key=lambda row: (
                int(row['fully_capped_seeds']), float(row['mean_evaluation_steps'] or '-inf'),
            ))
            mlp_rates = rate_pair(mlp_reference)
            print(f'MLP grid winner: {mlp_rates[0]:g}/{mlp_rates[1]:g}', flush=True)
            mlp_transfers = [
                (True, width, (*mlp_rates, seed), RESULTS / f'MLP_Transfer_W{width}')
                for seed in SEEDS for width in MLP_WIDTHS[:-1] if mlp_rates != DEFAULT_RATES
            ]
            if not run_tasks(pool, mlp_transfers):
                return 1

        comparison = []
        for mlp, widths, rates in ((True, MLP_WIDTHS, mlp_rates), (False, KAN_WIDTHS, kan_rates)):
            family = 'Tanh MLP' if mlp else 'PhyKAN with output gains'
            prefix = 'MLP' if mlp else 'PhyKAN'
            for width in widths:
                for seed in SEEDS:
                    row = common[mlp, width, seed]
                    comparison.append({'family': family, 'width': width, 'setting': 'Common rates', **row})
                    job = (*rates, seed)
                    if rates == DEFAULT_RATES:
                        tuned = row
                    elif width != widths[-1]:
                        tuned = saved_result(job, RESULTS / f'{prefix}_Transfer_W{width}', width, mlp)
                    elif mlp:
                        tuned = saved_result(job, MLP_SWEEP, width, mlp)
                    else:
                        folder = OUTPUTS / kan_anchors[seed]['path']
                        tuned = read_result(job, folder, width=width, depth=ONE_LAYER)
                    assert tuned is not None
                    comparison.append({'family': family, 'width': width, 'setting': 'Tuned rates', **tuned})
        write_csv(RESULTS / 'comparison_seed_results.csv', comparison)
    return 0


if __name__ == '__main__':
    sys.exit(main())
