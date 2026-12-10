"""Sweep the initial layer sensitivity for width-3 PhyKAN PPO."""

import argparse
from concurrent.futures import ThreadPoolExecutor, wait
import fcntl
from pathlib import Path
import subprocess
import sys

from run_ppo_action_noise import CRITIC_LR, SEEDS, TRAINER, TRAINING_STEPS, VALUE_SCALE, validate


DEFAULT_OUTPUT = TRAINER.parent / 'PPO_Results' / 'Actor_Initialisation'
INITIAL_ACTION_STD = 0.15
CONTROL_SENSITIVITY = 1.3
SENSITIVITIES = (1.1, 1.6)


def run_folder(root, sensitivity, seed):
    # Preserve the paths of the completed sweep runs.
    return root / f'Gain={sensitivity:.1f}, Seed={seed}'


def run(root, sensitivity, seed):
    folder = run_folder(root, sensitivity, seed)
    folder.mkdir(exist_ok=True)
    marker = folder / 'completed.txt'
    try:
        if marker.is_file():
            validate(folder, INITIAL_ACTION_STD, seed)
            print(f'Skipped completed {folder.name}', flush=True)
            return True
        command = [
            sys.executable, '-B', str(TRAINER), '--seed', str(seed), '--steps', str(TRAINING_STEPS),
            '--value-scale', str(VALUE_SCALE), '--critic-lr', str(CRITIC_LR),
            '--initial-action-std', str(INITIAL_ACTION_STD), '--actor-init-sensitivity', str(sensitivity),
            '--output-dir', str(folder),
        ]
        print(f'Started {folder.name}', flush=True)
        with (folder / 'training.log').open('a') as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
        evaluation = validate(folder, INITIAL_ACTION_STD, seed)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f'Failed {folder.name}: {error}', flush=True)
        return False
    pending_marker = marker.with_suffix('.tmp')
    pending_marker.write_text(f'{TRAINING_STEPS} steps\n')
    pending_marker.replace(marker)
    print(f'Completed {folder.name}, mean evaluation {evaluation.mean():.1f}', flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=10)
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
            jobs = [pool.submit(run, args.output_dir, sensitivity, seed)
                    for seed in SEEDS for sensitivity in SENSITIVITIES]
            pending = set(jobs)
            while pending:
                _, pending = wait(pending, timeout=20)
                print(f'{len(jobs) - len(pending)}/{len(jobs)} jobs finished.', flush=True)
    return 0 if all(job.result() for job in jobs) else 1


if __name__ == '__main__':
    sys.exit(main())
