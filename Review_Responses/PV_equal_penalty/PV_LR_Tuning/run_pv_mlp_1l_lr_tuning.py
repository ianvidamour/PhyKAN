#!/usr/bin/env python3
"""Tune the actor and critic learning rates for one-layer PV MLPs."""

import argparse
from dataclasses import asdict, dataclass
from itertools import product
import json
from math import isfinite
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from statistics import mean


PV_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PV_DIR))
OUTPUT_DIR = PV_DIR / 'HPC_Data' / 'Hyperparameter_Tuning' / 'MLPs' / '1L' / 'Learning_Rate' / 'Tuning'
TUNING_SEEDS = range(3)
ACTOR_RATES = (1e-4, 3e-5, 3e-4)
CRITIC_RATES = (1e-3, 3e-4, 3e-3)
WIDTHS = (10, 100, 1000)
EPISODES = 2000
EVALUATION_EPISODES = 100
VOLTAGE_BOUNDARY_PENALTY = -1.0


@dataclass(frozen=True)
class Job:
    width: int
    actor_lr: float
    critic_lr: float
    seed: int
    evaluation_seed: int


def tuning_jobs(width):
    return [
        Job(width, actor_lr, critic_lr, seed, 1000 + seed)
        for actor_lr, critic_lr, seed in product(ACTOR_RATES, CRITIC_RATES, TUNING_SEEDS)
    ]


def result_path(output, width, index):
    return output / 'tuning' / f'width_{width}' / f'{index:03d}.json'


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as temporary:
        json.dump(value, temporary, indent=2, allow_nan=False)
        temporary.write('\n')
    Path(temporary.name).replace(path)


def read_result(path, job):
    result = json.loads(path.read_text())
    if (result['job'] != asdict(job) or result['hidden_layers'] != 1
            or result['voltage_boundary_penalty'] != VOLTAGE_BOUNDARY_PENALTY):
        raise ValueError(f'Result {path} was generated for a different job')
    score = result['score']
    if score is not None and not isfinite(score):
        raise ValueError(f'Result {path} has an invalid score')
    return result


def run_job(job, path, data_dir, *, episodes, evaluation_episodes):
    from pv_lr_models import train_and_evaluate

    if path.exists():
        result = read_result(path, job)
        if result['episodes'] != episodes or result['evaluation_episodes'] != evaluation_episodes:
            raise ValueError(f'Result {path} used a different number of episodes')
        print(f'Already completed: {path}')
        return

    print(job, flush=True)
    # Four state inputs, one output, and a bias for each hidden and output unit.
    count = 6 * job.width + 1
    result = {'job': asdict(job), 'hidden_layers': 1,
              'voltage_boundary_penalty': VOLTAGE_BOUNDARY_PENALTY, 'actor_parameters': count,
              'episodes': episodes, 'evaluation_episodes': evaluation_episodes}
    try:
        score, trained_count = train_and_evaluate(
            1, None, job.width, job.actor_lr, job.critic_lr, job.seed, job.evaluation_seed,
            data_dir, episodes=episodes, evaluation_episodes=evaluation_episodes,
        )
    except FloatingPointError as error:
        result.update(score=None, error=str(error))
    else:
        if count != trained_count:
            raise ValueError(f'Expected {count} actor parameters, found {trained_count}')
        result['score'] = score
    write_json(path, result)


def select_rates(output, *, episodes, evaluation_episodes):
    rankings = {}
    selected = {}
    for width in WIDTHS:
        candidates = {}
        for index, job in enumerate(tuning_jobs(width)):
            path = result_path(output, width, index)
            result = read_result(path, job)
            if result['episodes'] != episodes or result['evaluation_episodes'] != evaluation_episodes:
                raise ValueError(f'Result {path} used a different number of episodes')
            key = (job.actor_lr, job.critic_lr)
            candidates.setdefault(key, []).append(result['score'])

        entries = []
        for (actor_lr, critic_lr), scores in candidates.items():
            mean_score = mean(scores) if all(score is not None for score in scores) else None
            entries.append({'actor_lr': actor_lr, 'critic_lr': critic_lr,
                            'mean_score': mean_score, 'scores': scores})
        valid = [entry for entry in entries if entry['mean_score'] is not None]
        rankings[width] = entries
        selected[width] = max(valid, key=lambda entry: entry['mean_score'], default=None)
        print(f'Width {width}: {selected[width]}', flush=True)

    write_json(output / 'tuning_summary.json', {
        'hidden_layers': 1, 'voltage_boundary_penalty': VOLTAGE_BOUNDARY_PENALTY,
        'episodes': episodes, 'evaluation_episodes': evaluation_episodes,
        'training_seeds': list(TUNING_SEEDS), 'evaluation_seeds': [1000 + seed for seed in TUNING_SEEDS],
        'selected': selected, 'candidates': rankings,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('tune', 'select'))
    parser.add_argument('--width', type=int, choices=WIDTHS)
    parser.add_argument('--job', type=int, help='Slurm array index within one width')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--episodes', type=int, default=EPISODES)
    parser.add_argument('--evaluation-episodes', type=int, default=EVALUATION_EPISODES)
    parser.add_argument('--dry-run', action='store_true', help='Print job settings without training')
    args = parser.parse_args()
    if min(args.threads, args.episodes, args.evaluation_episodes) < 1:
        parser.error('Threads and episode counts must be positive')
    episode_settings = {'episodes': args.episodes, 'evaluation_episodes': args.evaluation_episodes}

    if args.stage == 'select':
        if args.dry_run or args.width is not None or args.job is not None:
            parser.error('select does not take --width, --job or --dry-run')
        try:
            select_rates(args.output_dir, **episode_settings)
        except FileNotFoundError as error:
            parser.error(f'Finish the tuning arrays before selecting rates. Missing {error.filename}')
        return

    if args.width is None:
        parser.error('tune requires --width')
    jobs = tuning_jobs(args.width)
    if args.job is None and args.dry_run:
        for index, job in enumerate(jobs):
            print(index, job)
        return
    if args.job is None or not 0 <= args.job < len(jobs):
        parser.error(f'--job must be between 0 and {len(jobs) - 1}')
    job = jobs[args.job]
    if args.dry_run:
        print(job)
        return

    import torch

    torch.set_num_threads(args.threads)
    run_job(job, result_path(args.output_dir, args.width, args.job),
            PV_DIR, **episode_settings)


if __name__ == '__main__':
    main()
