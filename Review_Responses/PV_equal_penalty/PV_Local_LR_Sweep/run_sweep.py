"""Train a five-point PhyKAN learning-rate neighbourhood on the local CPU."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys


# Keep each independent training process to one numerical thread.
for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[variable] = '1'

DIRECTORY = Path(__file__).resolve().parent
PV_DIR = DIRECTORY.parent
sys.path.insert(0, str(PV_DIR / 'PV_Seed_Diagnostics'))

ARCHIVED_RESULTS = (
    PV_DIR / 'HPC_Data' / 'Hyperparameter_Tuning' / 'KANs' /
    'Learning_Rate_Followups' / '1L_6filt'
)
CONDITION = 'scaled_critic_action'
GRID = {
    'center': (0.001, 0.003),
    'actor_lower': (0.0003, 0.003),
    'actor_higher': (0.003, 0.003),
    'critic_lower': (0.001, 0.001),
    'critic_higher': (0.001, 0.01),
}


def verify_grid():
    summary = json.loads((ARCHIVED_RESULTS / 'adaptive' / 'summary.json').read_text())
    selected = summary['selected']
    center = (selected['actor_lr'], selected['critic_lr'])
    if center != GRID['center']:
        raise ValueError(f'Archived selected pair changed: {center}')
    actor_rates = summary['actor_rates']
    critic_rates = summary['critic_rates']
    a = actor_rates.index(center[0])
    c = critic_rates.index(center[1])
    expected = [
        center, (actor_rates[a - 1], center[1]), (actor_rates[a + 1], center[1]),
        (center[0], critic_rates[c - 1]), (center[0], critic_rates[c + 1]),
    ]
    if list(GRID.values()) != expected:
        raise ValueError(f'Grid points differ from the archived neighbourhood: {expected}')


def run_trial(output, position, seed, episodes):
    from train import CRITIC_ACTION_SCALE, FILTERS, WIDTH, train
    from pv_support import MATCHED_VOLTAGE_BOUNDARY_PENALTY

    actor_lr, critic_lr = GRID[position]
    position_dir = output / position
    trial_dir = position_dir / CONDITION / f'seed_{seed}'
    result_path = trial_dir / 'result.json'
    settings = dict(seed=seed, condition=CONDITION, actor_lr=actor_lr, critic_lr=critic_lr,
                    width=WIDTH, filters=FILTERS, episodes=episodes,
                    critic_action_scale=CRITIC_ACTION_SCALE)
    if result_path.is_file():
        result = json.loads(result_path.read_text())
        if any(result.get(key) != value for key, value in settings.items()):
            raise ValueError(f'Existing result has different settings: {result_path}')
        return result
    if trial_dir.exists():
        timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
        trial_dir.rename(trial_dir.with_name(f'incomplete_seed_{seed}_{timestamp}'))

    position_dir.mkdir(parents=True, exist_ok=True)
    log_path = position_dir / f'seed_{seed}.log'
    with log_path.open('a', buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        print(json.dumps(dict(settings, voltage_boundary_penalty=MATCHED_VOLTAGE_BOUNDARY_PENALTY)))
        train(seed, CONDITION, episodes, position_dir, snapshot_every=100,
              actor_lr=actor_lr, critic_lr=critic_lr)
    return json.loads(result_path.read_text())


def run(output, episodes, seeds, workers, positions):
    verify_grid()
    output.mkdir(parents=True, exist_ok=True)
    jobs = [(position, seed) for position in positions for seed in seeds]
    failures = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        pending = {pool.submit(run_trial, output, *job, episodes): job for job in jobs}
        for future in as_completed(pending):
            position, seed = pending[future]
            try:
                result = future.result()
            except Exception as error:
                failures.append((position, seed, str(error)))
                print(f'{position}, seed {seed} failed: {error}', flush=True)
            else:
                score = result['historical_evaluation_score']
                print(f'{position}, seed {seed} complete: original-protocol power {score:.2%}', flush=True)
    if failures:
        raise SystemExit(f'{len(failures)} trials failed; see the per-trial logs')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DIRECTORY / 'runs')
    parser.add_argument('--episodes', type=int, default=2000)
    parser.add_argument('--seeds', type=int, nargs='+', default=(0, 1, 2))
    parser.add_argument('--workers', type=int, default=15)
    parser.add_argument('--positions', choices=GRID, nargs='+', default=tuple(GRID))
    args = parser.parse_args()
    if min(args.episodes, args.workers) < 1:
        parser.error('episodes and workers must be positive')
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.positions)) != len(args.positions):
        parser.error('seeds and positions must be unique')
    run(args.output, args.episodes, args.seeds, args.workers, args.positions)
