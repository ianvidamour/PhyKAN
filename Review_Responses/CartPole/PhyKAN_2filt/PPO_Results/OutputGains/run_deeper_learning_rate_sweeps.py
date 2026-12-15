"""Transfer the one-layer winner, then tune PPO learning rates at depths 2 and 3."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
from itertools import product
import sys

import numpy as np
import torch

from run_learning_rate_sweep import (
    EVALUATION_EPISODES, EXTENDED_RATES, EXTENDED_SWEEP_DIR, MIDPOINT_RATE, OUTPUTS, SEEDS,
    TRAINING_STEPS, completed_result, read_result, run_job, summarise, write_csv,
)


RESULTS = OUTPUTS / 'Learning_Rate_Deeper'
DEPTHS = (2, 3)


def one_layer_reference():
    with (EXTENDED_SWEEP_DIR / 'grid_summary.csv').open() as file:
        grid = list(csv.DictReader(file))
    assert len(grid) == len(EXTENDED_RATES) ** 2
    selected = max(grid, key=lambda row: (
        int(row['fully_capped_seeds']), float(row['mean_evaluation_steps'] or '-inf'),
    ))
    return {
        'hidden_layers': 1, 'width': 4, 'output_gains': True,
        'actor_init': 'orthogonal-steep', 'actor_init_gain': 1.3, 'value_scale': 1,
        'training_steps': TRAINING_STEPS, 'evaluation_episodes': EVALUATION_EPISODES,
        **selected,
    }


def existing_baselines(widths):
    baselines = {}
    initialisations = {}
    for depth, width in widths.items():
        sweep = OUTPUTS / ('Sweep_2L' if depth == 2 else 'Sweep')
        baselines[depth] = []
        initialisations[depth] = {}
        for seed in SEEDS:
            folder = sweep / f'N={width}, Seed={seed}'
            assert (folder / 'completed.json').is_file(), folder
            baseline_job = (MIDPOINT_RATE, MIDPOINT_RATE, seed)
            baselines[depth].append(read_result(baseline_job, folder, width=width, depth=depth))
            with (folder / 'training.log').open() as log:
                initialisations[depth][seed] = log.readline()
    return baselines, initialisations


def transfer_summary(baselines, transfer_jobs, rate_pair, widths, results, read_job):
    grid = []
    for depth, width in widths.items():
        for condition, records in (
            ('default rates', baselines[depth]),
            ('one-layer winner', [
                read_job(depth, job)
                for trial_depth, job in transfer_jobs if trial_depth == depth
            ]),
        ):
            assert len(records) == len(SEEDS) and all(row is not None for row in records)
            lengths = [row['mean_evaluation_steps'] for row in records if row['status'] == 'completed']
            fully_capped = sum(row['episodes_at_cap'] == EVALUATION_EPISODES for row in records)
            actor_lr, critic_lr = (MIDPOINT_RATE, MIDPOINT_RATE) if condition == 'default rates' else rate_pair
            grid.append({
                'hidden_layers': depth, 'width': width, 'condition': condition,
                'actor_lr': actor_lr, 'critic_lr': critic_lr, 'seeds': len(SEEDS),
                'evaluated_seeds': len(lengths), 'fully_capped_seeds': fully_capped,
                'mean_evaluation_steps': np.mean(lengths) if lengths else None,
            })
            print(f'{depth}L {condition} at {actor_lr:g}/{critic_lr:g}: '
                  f'{fully_capped}/{len(SEEDS)} fully capped.', flush=True)
    write_csv(results / 'transfer_summary.csv', grid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument(
        '--widths', type=int, nargs=2, choices=(2, 3, 4), default=(2, 2),
        help='Width of the two-layer model, followed by width of the three-layer model',
    )
    parser.add_argument('--transfer-only', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    torch.set_num_threads(1)
    widths = dict(zip(DEPTHS, args.widths, strict=True))
    results = RESULTS
    if tuple(args.widths) != (2, 2):
        results = RESULTS.with_name(f'{RESULTS.name}_W{widths[2]}_W{widths[3]}')

    reference = one_layer_reference()
    rate_pair = float(reference['actor_lr']), float(reference['critic_lr'])
    assert all(rate in EXTENDED_RATES for rate in rate_pair)
    baselines, initialisations = existing_baselines(widths)
    transfer_jobs = [(depth, (*rate_pair, seed)) for seed in SEEDS for depth in DEPTHS]
    remaining_jobs = [
        (depth, (actor_lr, critic_lr, seed))
        for seed in SEEDS
        for actor_lr, critic_lr in product(EXTENDED_RATES, repeat=2)
        if (actor_lr, critic_lr) != rate_pair
        for depth in DEPTHS
    ]
    jobs = transfer_jobs if args.transfer_only else transfer_jobs + remaining_jobs

    def read_job(depth, job):
        return completed_result(job, results / f'{depth}L', width=widths[depth], depth=depth)

    if args.dry_run:
        completed = sum(read_job(depth, job) is not None for depth, job in jobs)
        print(f'{completed}/{len(jobs)} verified. Transfer the {rate_pair[0]:g}/{rate_pair[1]:g} pair first.')
        return 0

    results.mkdir(parents=True, exist_ok=True)
    with (results / 'sweep.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('the deeper learning-rate sweeps are already running')

        write_csv(results / 'one_layer_reference.csv', [reference])
        pending = [(depth, job) for depth, job in jobs if read_job(depth, job) is None]
        transfer_set = set(transfer_jobs)
        print(f'Running {len(pending)} jobs with {args.workers} workers.', flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                (depth, job): pool.submit(
                    run_job, job, initialisations[depth], results / f'{depth}L', width=widths[depth], depth=depth,
                )
                for depth, job in pending
            }
            expected_transfer = [future for trial, future in futures.items() if trial in transfer_set]
            if all(future.result() for future in expected_transfer):
                transfer_summary(baselines, transfer_jobs, rate_pair, widths, results, read_job)
            succeeded = all([future.result() for future in futures.values()])
        if not succeeded:
            return 1
        if not args.transfer_only:
            for depth in DEPTHS:
                rows = [read_job(depth, job) for trial_depth, job in jobs if trial_depth == depth]
                assert all(row is not None for row in rows)
                print(f'{depth}L grid results', flush=True)
                summarise(rows, results / f'{depth}L', EXTENDED_RATES)
    return 0


if __name__ == '__main__':
    sys.exit(main())
