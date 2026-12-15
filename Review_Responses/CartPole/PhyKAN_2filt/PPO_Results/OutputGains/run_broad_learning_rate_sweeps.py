"""Fill the missing cells in the union of the PPO learning-rate grids."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
from itertools import product
import sys

import torch

from run_learning_rate_sweep import (
    EXTENDED_RATES, EXTENDED_SWEEP_DIR, MIDPOINT_RATE, OUTPUTS, RATES, SEEDS, SWEEP_DIR,
    completed_result, read_result, run_job, summarise, write_csv,
)


RESULTS = OUTPUTS / 'Learning_Rate_Broad'
WIDER_SWEEPS = OUTPUTS / 'Learning_Rate_Deeper_W4_W3'
ARCHITECTURES = (
    (1, 4, 'Sweep_1L', (SWEEP_DIR, EXTENDED_SWEEP_DIR)),
    (2, 4, 'Sweep_2L', (WIDER_SWEEPS / '2L',)),
    (3, 3, 'Sweep', (WIDER_SWEEPS / '3L',)),
)
BROAD_RATES = tuple(sorted(set(RATES) | set(EXTENDED_RATES)))


def previous_jobs(sources, baseline, width):
    paths = {}
    for source in sources:
        with (source / 'seed_results.csv').open(newline='') as file:
            for row in csv.DictReader(file):
                job = float(row['actor_lr']), float(row['critic_lr']), int(row['seed'])
                folder = OUTPUTS / row['path']
                if job in paths and paths[job] != folder:
                    raise ValueError(f'Conflicting prior runs for {job}: {paths[job]} and {folder}')
                paths[job] = folder
    for seed in SEEDS:
        paths[MIDPOINT_RATE, MIDPOINT_RATE, seed] = OUTPUTS / baseline / f'N={width}, Seed={seed}'
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    torch.set_num_threads(1)
    widths = {depth: width for depth, width, _, _ in ARCHITECTURES}
    reused = {
        depth: previous_jobs(sources, baseline, width)
        for depth, width, baseline, sources in ARCHITECTURES
    }
    initialisations = {depth: {} for depth in widths}
    for depth, paths in reused.items():
        for seed in SEEDS:
            baseline_job = MIDPOINT_RATE, MIDPOINT_RATE, seed
            folder = paths[baseline_job]
            with (folder / 'training.log').open() as log:
                initialisations[depth][seed] = log.readline()

    def read_job(depth, job):
        folder = reused[depth].get(job)
        width = widths[depth]
        if folder is not None:
            if not any((folder / marker).is_file() for marker in ('completed.txt', 'completed.json')):
                raise ValueError(f'Missing completion marker in {folder}')
            return read_result(job, folder, width=width, depth=depth)
        return completed_result(job, RESULTS / f'{depth}L', width=width, depth=depth)

    # Interleave architectures and rate pairs so each completed seed can be
    # compared across the whole grid during a long sweep.
    jobs = [
        (depth, (actor_lr, critic_lr, seed))
        for seed in SEEDS
        for actor_lr, critic_lr in product(BROAD_RATES, repeat=2)
        for depth in widths
    ]
    if args.dry_run:
        completed = sum(read_job(depth, job) is not None for depth, job in jobs)
        print(f'{completed}/{len(jobs)} verified, {len(jobs) - completed} pending.')
        return 0

    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / 'sweep.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('the broad learning-rate sweep is already running')

        previous = {(depth, job): read_job(depth, job) for depth, job in jobs}
        pending = [trial for trial, result in previous.items() if result is None]
        print(f'{len(jobs) - len(pending)}/{len(jobs)} verified. '
              f'Running {len(pending)} jobs with {args.workers} workers.', flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [
                pool.submit(run_job, job, initialisations[depth], RESULTS / f'{depth}L',
                            width=widths[depth], depth=depth)
                for depth, job in pending
            ]
            succeeded = all([future.result() for future in futures])
        if not succeeded:
            return 1

        selections = []
        for depth, width in widths.items():
            directory = RESULTS / f'{depth}L'
            rows = [
                previous[depth, job] or read_job(depth, job)
                for trial_depth, job in jobs if trial_depth == depth
            ]
            assert all(row is not None for row in rows)
            print(f'{depth}L width {width} grid results', flush=True)
            summarise(rows, directory, BROAD_RATES)
            with (directory / 'grid_summary.csv').open(newline='') as file:
                best = max(csv.DictReader(file), key=lambda row: (
                    int(row['fully_capped_seeds']), float(row['mean_evaluation_steps'] or '-inf'),
                ))
            selections.append({'hidden_layers': depth, 'width': width, **best})
        write_csv(RESULTS / 'optimised_settings.csv', selections)
    return 0


if __name__ == '__main__':
    sys.exit(main())
