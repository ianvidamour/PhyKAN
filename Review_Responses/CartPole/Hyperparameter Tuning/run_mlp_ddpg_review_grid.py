"""Run the existing MLP DDPG grids and record rate selections for the review."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import fcntl
from pathlib import Path
import re
import subprocess
import sys
from zipfile import is_zipfile

import numpy as np


ROOT = Path(__file__).resolve().parent
CARTPOLE = ROOT.parent
LAUNCHERS = CARTPOLE / 'PhyKAN_2filt' / 'MLP_CartPole_HPC_Tuning' / 'Hyperparameter Tuning'
MLP_OUTPUT = ROOT / 'MLPs' / 'DDPG'
TRAINERS = {
    'ReLU': 'NN_CartPole_continuous_HPC_ReLU_tuning.py',
    'SiLU': 'NN_CartPole_continuous_HPC_tuning.py',
}
LABEL = re.compile(
    r'Job (\d+): (CartPole DDPG MLP (\w+), \w+, N=(\d+), '
    r'Actor LR=([\de-]+), Critic LR=([\de-]+), Run=(\d+))'
)
PEAK_TARGET = 499


def planned_jobs():
    for activation, trainer in TRAINERS.items():
        launcher = LAUNCHERS / trainer
        plan = subprocess.check_output(
            [sys.executable, '-B', str(launcher), '--dry-run'], text=True
        )
        output = MLP_OUTPUT / activation / '3-hidden-layers'
        for line in plan.splitlines():
            index, label, _, width, actor_lr, critic_lr, _ = LABEL.fullmatch(line).groups()
            yield activation, int(index), output, label, int(width), float(actor_lr), float(critic_lr)


def results(output, label):
    trial_path = output / f'Trial Lengths, {label}.npy'
    try:
        lengths = np.load(trial_path, allow_pickle=False)
    except (OSError, ValueError, EOFError):
        return None
    if (
        lengths.shape == (1000,)
        and np.all((lengths >= 1) & (lengths <= 500))
        and all(is_zipfile(output / f'{role} Network, {label}.pt') for role in ('Actor', 'Critic'))
    ):
        return lengths
    return None


def run_job(job):
    activation, index, output, label, *_ = job
    logs = output / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, '-B', '-u', str(LAUNCHERS / TRAINERS[activation]),
        '--job', str(index), '--threads', '1',
    ]
    with (logs / f'job-{index:03}.log').open('a') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
    successful = results(output, label) is not None
    print(f'{"Completed" if successful else "Failed"} {activation} job {index}', flush=True)
    return successful


def summarise(jobs):
    sys.path.insert(0, str(CARTPOLE))
    from plot_ddpg_parameter_scaling import exponential_average, mlp_actor_parameters

    groups = {}
    for activation, _, output, label, width, actor_lr, critic_lr in jobs:
        scores = groups.setdefault((activation, width, actor_lr, critic_lr), [])
        lengths = results(output, label)
        if lengths is not None:
            scores.append(exponential_average(lengths).max())

    summary = []
    for (activation, width, actor_lr, critic_lr), scores in sorted(groups.items()):
        summary.append({
            'activation': activation,
            'width': width,
            'actor_parameters': mlp_actor_parameters(width),
            'actor_lr': actor_lr,
            'critic_lr': critic_lr,
            'completed_runs': len(scores),
            'runs_with_peak_at_least_499': sum(score >= PEAK_TARGET for score in scores),
            'minimum_peak': min(scores) if scores else '',
            'mean_peak': np.mean(scores) if scores else '',
            'selected': False,
        })

    for activation, width in sorted({key[:2] for key in groups}):
        cells = [row for row in summary if (row['activation'], row['width']) == (activation, width)]
        if any(row['completed_runs'] != 10 for row in cells):
            continue
        criteria = ('runs_with_peak_at_least_499', 'minimum_peak', 'mean_peak')
        best = max(tuple(row[field] for field in criteria) for row in cells)
        for row in cells:
            row['selected'] = tuple(row[field] for field in criteria) == best

    MLP_OUTPUT.mkdir(parents=True, exist_ok=True)
    for filename, rows in (
        ('review_grid_summary.csv', summary),
        ('review_selected_rates.csv', [row for row in summary if row['selected']]),
    ):
        destination = MLP_OUTPUT / filename
        staging = destination.with_suffix('.tmp')
        with staging.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=summary[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        staging.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--skip-timing-jobs', action='store_true', help='Skip jobs 0, 250, and 500 during the first run')
    parser.add_argument('--summary-only', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    jobs = list(planned_jobs())
    MLP_OUTPUT.mkdir(parents=True, exist_ok=True)
    with (MLP_OUTPUT / 'review_grid.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.summary_only:
            summarise(jobs)
            return
        todo = [
            job for job in jobs
            if (not args.skip_timing_jobs or job[1] not in (0, 250, 500))
            and results(job[2], job[3]) is None
        ]
        # Interleave activations and widths so all six comparisons advance together.
        todo.sort(key=lambda job: (job[1] % 250, job[1] // 250, job[0]))
        print(f'Starting {len(todo)} jobs with {args.workers} workers', flush=True)
        all_succeeded = True
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_job, job) for job in todo]
            for done, future in enumerate(as_completed(futures), start=1):
                all_succeeded = future.result() and all_succeeded
                if done % 50 == 0:
                    summarise(jobs)
        summarise(jobs)
        if not all_succeeded:
            raise SystemExit('Some jobs failed. Rerun to retry the missing jobs.')


if __name__ == '__main__':
    main()
