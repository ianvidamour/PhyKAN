#!/usr/bin/env python3
"""Run the PV learning-rate grid, select rates, and score larger PhyKANs."""

import argparse
from dataclasses import asdict, dataclass
from itertools import product
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from statistics import mean


PV_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PV_DIR))
OUTPUT_DIR = PV_DIR / 'HPC_Data' / 'Hyperparameter_Tuning'


def model_output_dir(output, model):
    if model == 'MLP_2L':
        return output / 'MLPs' / '2L' / 'Learning_Rate_Followups'
    return output / 'KANs' / 'Learning_Rate_Followups' / model
TUNING_SEEDS = range(3)
LARGE_MODEL_SEEDS = range(10, 20)
PARAMETER_TARGETS = (10_000, 100_000)
LR_MULTIPLIERS = (1.0, 0.3, 3.0)

# depth, filters per edge, width, baseline actor LR, baseline critic LR
MODELS = {
    '1L_2filt': (1, 2, 20, 1e-3, 1e-2),
    '2L_2filt': (2, 2, 20, 1e-3, 1e-2),
    '1L_6filt': (1, 6, 20, 1e-3, 1e-2),
    '2L_6filt': (2, 6, 20, 1e-3, 1e-2),
    'MLP_2L': (2, None, 1000, 1e-4, 1e-3),
}


def actor_parameters(depth, filters, width):
    edges = 5 * width + (depth - 1) * width**2
    if filters is None:
        return edges + depth * width + 1
    return edges * filters * 3


def width_for_target(depth, filters, parameter_target):
    width = 1
    while actor_parameters(depth, filters, width) < parameter_target:
        width += 1
    return min((max(1, width - 1), width),
               key=lambda candidate: abs(actor_parameters(depth, filters, candidate) - parameter_target))


@dataclass(frozen=True)
class Job:
    model: str
    width: int
    actor_lr: float
    critic_lr: float
    seed: int
    evaluation_seed: int
    parameter_target: int | None = None


def tuning_jobs():
    jobs = []
    for model, (_, _, width, baseline_actor_lr, baseline_critic_lr) in MODELS.items():
        for actor_factor, critic_factor, seed in product(LR_MULTIPLIERS, LR_MULTIPLIERS, TUNING_SEEDS):
            jobs.append(Job(model, width, baseline_actor_lr * actor_factor,
                            baseline_critic_lr * critic_factor, seed, 1000 + seed))
    return jobs


def large_jobs(selected_rates):
    jobs = []
    for model, rates in selected_rates.items():
        depth, filters, _, _, _ = MODELS[model]
        if filters is None:
            continue
        for target, seed in product(PARAMETER_TARGETS, LARGE_MODEL_SEEDS):
            width = width_for_target(depth, filters, target)
            jobs.append(Job(model, width, rates['actor_lr'], rates['critic_lr'], seed, 2000 + seed, target))
    return jobs


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as temporary:
        json.dump(value, temporary, indent=2, allow_nan=False)
        temporary.write('\n')
    Path(temporary.name).replace(path)


def read_result(path, job):
    result = json.loads(path.read_text())
    if result['job'] != asdict(job):
        raise ValueError(f'Result {path} was generated for a different job')
    if 'voltage_boundary_penalty' in result:
        from pv_support import MATCHED_VOLTAGE_BOUNDARY_PENALTY

        if result['voltage_boundary_penalty'] != MATCHED_VOLTAGE_BOUNDARY_PENALTY:
            raise ValueError(f'Result {path} used a different voltage-boundary penalty')
    return result


def run_job(job, path, data_dir, *, episodes=2000, evaluation_episodes=100, retry_failed=False):
    from pv_lr_models import train_and_evaluate
    from pv_support import MATCHED_VOLTAGE_BOUNDARY_PENALTY

    if path.exists():
        result = read_result(path, job)
        if result['episodes'] != episodes or result['evaluation_episodes'] != evaluation_episodes:
            raise ValueError(f'Result {path} used a different number of episodes')
        if result['score'] is not None or not retry_failed:
            print(f'Already recorded: {path}')
            return

    print(job, flush=True)
    depth, filters, _, _, _ = MODELS[job.model]
    count = actor_parameters(depth, filters, job.width)
    result = {'job': asdict(job), 'actor_parameters': count,
              'episodes': episodes, 'evaluation_episodes': evaluation_episodes,
              'voltage_boundary_penalty': MATCHED_VOLTAGE_BOUNDARY_PENALTY}
    try:
        score, trained_count = train_and_evaluate(
            depth, filters, job.width, job.actor_lr, job.critic_lr, job.seed, job.evaluation_seed,
            data_dir, episodes=episodes, evaluation_episodes=evaluation_episodes,
        )
    except FloatingPointError as error:
        result.update(score=None, error=str(error))
        print(f'Numerical failure recorded in {path}: {error}', flush=True)
    else:
        if count != trained_count:
            raise ValueError(f'Expected {count} actor parameters, found {trained_count}')
        result['score'] = score
    write_json(path, result)


def select_rates(output, *, episodes=2000, evaluation_episodes=100):
    candidates = {}
    jobs = tuning_jobs()
    for index, job in enumerate(jobs):
        path = model_output_dir(output, job.model) / 'tuning' / f'{index:03d}.json'
        result = read_result(path, job)
        if result['episodes'] != episodes or result['evaluation_episodes'] != evaluation_episodes:
            raise ValueError(f'Result {path} used a different number of episodes')
        key = (job.model, job.actor_lr, job.critic_lr)
        candidates.setdefault(key, []).append(result['score'])

    rankings = {model: [] for model in MODELS}
    for (model, actor_lr, critic_lr), scores in candidates.items():
        mean_score = mean(scores) if all(score is not None for score in scores) else None
        rankings[model].append({'actor_lr': actor_lr, 'critic_lr': critic_lr,
                                'mean_score': mean_score, 'scores': scores})

    selected = {}
    for model, entries in rankings.items():
        valid = [entry for entry in entries if entry['mean_score'] is not None]
        if not valid:
            raise ValueError(f'{model} has no LR pair with a finite score for every repeat')
        selected[model] = max(valid, key=lambda entry: entry['mean_score'])
        print(model, selected[model], flush=True)
    for model, model_selected in selected.items():
        write_json(model_output_dir(output, model) / 'tuning_summary.json',
                   {'selected': model_selected, 'candidates': rankings[model]})
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('tune', 'select', 'scale'))
    parser.add_argument('--job', type=int, help='Slurm array index')
    parser.add_argument('--model', choices=MODELS, help='Limit the array to one architecture')
    parser.add_argument('--parameter-target', type=int, choices=PARAMETER_TARGETS,
                        help='Limit the scaling array to one parameter budget')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--data-dir', type=Path, default=PV_DIR)
    parser.add_argument('--dry-run', action='store_true', help='Print job settings without training')
    parser.add_argument('--retry-failed', action='store_true',
                        help='Retry a task whose saved result has no score')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    if args.stage == 'select':
        if args.dry_run or args.retry_failed or any(
            value is not None for value in (args.job, args.model, args.parameter_target)
        ):
            parser.error('select does not take job filters, --dry-run or --retry-failed')
        try:
            select_rates(args.output_dir)
        except FileNotFoundError as error:
            parser.error(f'Finish the tuning arrays before selecting rates. Missing {error.filename}')
        return
    if args.stage == 'tune':
        if args.parameter_target is not None:
            parser.error('--parameter-target applies only to scale')
        jobs = tuning_jobs()
        stage_name = 'tuning'
    else:
        if args.model is None:
            parser.error('scale requires --model so results can be stored under the correct model branch')
        if args.model == 'MLP_2L':
            parser.error('scale applies only to PhyKAN models')
        summary_path = model_output_dir(args.output_dir, args.model) / 'tuning_summary.json' if args.model else None
        if summary_path is None or not summary_path.is_file():
            parser.error(f'Run the rate-selection job before scaling. Missing {summary_path}')
        summary = json.loads(summary_path.read_text())
        jobs = large_jobs({args.model: summary['selected']})
        stage_name = 'scaled'
    indexed_jobs = [
        (index, job) for index, job in enumerate(jobs)
        if (args.model is None or job.model == args.model)
        and (args.parameter_target is None or job.parameter_target == args.parameter_target)
    ]
    if args.job is None and args.dry_run:
        for array_index, (_, job) in enumerate(indexed_jobs):
            print(array_index, job)
        return
    if args.job is None or not 0 <= args.job < len(indexed_jobs):
        parser.error(f'--job must be between 0 and {len(indexed_jobs) - 1}')
    result_index, job = indexed_jobs[args.job]
    if args.dry_run:
        print(job)
        return

    import torch

    torch.set_num_threads(args.threads)
    run_job(job, model_output_dir(args.output_dir, job.model) / stage_name / f'{result_index:03d}.json', args.data_dir, retry_failed=args.retry_failed)


if __name__ == '__main__':
    main()
