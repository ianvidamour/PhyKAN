#!/usr/bin/env python3
"""Run the expanded PV MLP grid on this machine using parallel CPU workers."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


PV_DIR = Path(__file__).resolve().parent
BUNDLE = 'PV_MLP_1L_LR_Expanded'
RESULTS = PV_DIR / 'HPC_Data' / 'Hyperparameter_Tuning' / 'MLPs' / '1L' / 'Learning_Rate' / 'Expanded'
WIDTHS = (1000, 100, 10)
NEW_JOB_IDS = range(27, 48)


def run_trial(driver, width, job, log_dir, environment):
    log_path = log_dir / f'width_{width}_job_{job:03d}.log'
    command = [sys.executable, '-u', str(driver), 'tune', '--width', str(width),
               '--job', str(job), '--threads', '1', '--output-dir', str(RESULTS)]
    with log_path.open('a') as log:
        result = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
    return result.returncode, log_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')

    environment = os.environ.copy()
    for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        environment[variable] = '1'
    log_dir = RESULTS / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix='pv-mlp-lr-local-') as temporary:
        with ZipFile(PV_DIR / 'HPC_Data' / 'Archives' / 'MLPs' / f'{BUNDLE}.zip') as archive:
            archive.extractall(temporary)
        bundle_dir = Path(temporary) / BUNDLE
        original_tuning = bundle_dir / 'HPC_Data' / BUNDLE / 'tuning'
        for original in sorted(original_tuning.glob('*/*.json')):
            destination = RESULTS / 'tuning' / original.relative_to(original_tuning)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                destination.write_bytes(original.read_bytes())
            if destination.read_bytes() != original.read_bytes():
                raise ValueError(f'Original trial record differs from the bundled copy: {destination}')

        driver = bundle_dir / 'PV_LR_Tuning' / 'run_pv_mlp_1l_lr_tuning.py'
        print(f'Running {len(WIDTHS) * len(NEW_JOB_IDS)} trials with {args.workers} CPU workers', flush=True)
        failures = []
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            trials = {
                executor.submit(run_trial, driver, width, job, log_dir, environment): (width, job)
                for width in WIDTHS for job in NEW_JOB_IDS
            }
            for completed, future in enumerate(as_completed(trials), start=1):
                width, job = trials[future]
                status, log = future.result()
                if status:
                    failures.append(log)
                outcome = f'failed (see {log})' if status else 'recorded'
                print(f'[{completed}/{len(trials)}] Width {width}, job {job:03d} {outcome}', flush=True)
        if failures:
            raise SystemExit(f'{len(failures)} trials failed. Rerun to resume from the recorded results.')
        subprocess.run([sys.executable, str(driver), 'select', '--output-dir', str(RESULTS)],
                       env=environment, check=True)


if __name__ == '__main__':
    main()
