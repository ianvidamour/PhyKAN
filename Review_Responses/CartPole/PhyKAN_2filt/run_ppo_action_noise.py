"""Sweep the initial action noise for width-3 PhyKAN PPO at value scale 16."""

import argparse
from concurrent.futures import ThreadPoolExecutor, wait
import csv
import fcntl
from pathlib import Path
import subprocess
import sys
from zipfile import is_zipfile

import numpy as np

from cartpole_support import MAX_EPISODE_STEPS


TRAINER = Path(__file__).resolve().with_name('run_ppo_value_scale.py')
DEFAULT_OUTPUT = TRAINER.parent / 'PPO_Results' / 'Action_Noise'
INITIAL_STDS = (0.15, 0.30, 0.90)
SEEDS = range(10)
TRAINING_STEPS = 100_000
VALUE_SCALE = 16
CRITIC_LR = 0.001


def run_folder(root, action_std, seed):
    return root / f'Initial SD={action_std:.2f}, Seed={seed}'


def validate(folder, action_std, seed):
    suffix = f'N=3, Seed={seed}'
    training = np.load(folder / f'PPO Training Trial Lengths, {suffix}.npy', allow_pickle=False)
    evaluation = np.load(folder / f'PPO Evaluation Trial Lengths, {suffix}.npy', allow_pickle=False)
    if not is_zipfile(folder / f'PPO Networks, {suffix}.pt'):
        raise ValueError('Missing or invalid PPO checkpoint')
    if training.ndim != 1 or not TRAINING_STEPS - MAX_EPISODE_STEPS <= training.sum() <= TRAINING_STEPS:
        raise ValueError('Unexpected training episode lengths')
    if evaluation.shape != (20,) or not np.all((evaluation >= 1) & (evaluation <= MAX_EPISODE_STEPS)):
        raise ValueError('Unexpected evaluation episode lengths')
    for filename, steps_key, count in [('rollout_metrics.csv', 'steps', 98), ('value_probes.csv', 'probe_step', 11)]:
        with (folder / filename).open() as file:
            rows = list(csv.DictReader(file))
        if (len(rows) != count or int(rows[-1][steps_key]) != TRAINING_STEPS
                or not np.isclose(float(rows[0]['action_std']), action_std)
                or not all(np.isfinite(float(value)) for row in rows for value in row.values())):
            raise ValueError(f'Invalid or incomplete telemetry in {filename}')
    return evaluation


def run(root, action_std, seed):
    folder = run_folder(root, action_std, seed)
    folder.mkdir(exist_ok=True)
    marker = folder / 'completed.txt'
    try:
        if marker.is_file():
            validate(folder, action_std, seed)
            print(f'Skipped completed {folder.name}', flush=True)
            return True
        command = [
            sys.executable, '-B', str(TRAINER), '--seed', str(seed), '--steps', str(TRAINING_STEPS),
            '--value-scale', str(VALUE_SCALE), '--critic-lr', str(CRITIC_LR),
            '--initial-action-std', str(action_std), '--output-dir', str(folder),
        ]
        print(f'Started {folder.name}', flush=True)
        with (folder / 'training.log').open('a') as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
        evaluation = validate(folder, action_std, seed)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f'Failed {folder.name}: {error}', flush=True)
        return False
    pending_marker = marker.with_suffix('.tmp')
    pending_marker.write_text(f'{TRAINING_STEPS} steps\n')
    pending_marker.replace(marker)
    capped = np.count_nonzero(evaluation == MAX_EPISODE_STEPS)
    print(f'Completed {folder.name}, mean {evaluation.mean():.1f}, capped {capped}/20', flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / 'sweep.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f'a sweep is already running in {args.output_dir}')
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(run, args.output_dir, std, seed) for seed in SEEDS for std in INITIAL_STDS]
            pending = set(jobs)
            while pending:
                _, pending = wait(pending, timeout=20)
                print(f'{len(jobs) - len(pending)}/{len(jobs)} jobs finished.', flush=True)
    return 0 if all(job.result() for job in jobs) else 1


if __name__ == '__main__':
    sys.exit(main())
