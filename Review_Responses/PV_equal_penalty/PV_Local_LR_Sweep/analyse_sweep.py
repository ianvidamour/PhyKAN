"""Score every checkpoint on common PV draws and compare the local endpoint grid."""

import argparse
import csv
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from run_sweep import ARCHIVED_RESULTS, CONDITION, DIRECTORY, GRID, PV_DIR

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import torch

sys.path.insert(0, str(PV_DIR / 'PV_Seed_Diagnostics'))
from probe import EVALUATION_STEPS, PROBE_SEED, common_draws, initial_states, rollout, snapshot_metrics
from train import CRITIC_ACTION_SCALE, FILTERS, WIDTH, make_kan, scale_critic_action


VALIDATION_SEED = PROBE_SEED + 1
EVALUATION_SCENARIOS = 256
COLOURS = ['#25272a', '#2166ac', '#5996c6', '#e27b36', '#a63821']
LABELS = {
    'center': 'Previous best',
    'actor_lower': 'Actor one step lower',
    'actor_higher': 'Actor one step higher',
    'critic_lower': 'Critic one step lower',
    'critic_higher': 'Critic one step higher',
}


def archive_rows():
    archive = {}
    paths = list(ARCHIVED_RESULTS.glob('tuning/*.json'))
    paths.extend(ARCHIVED_RESULTS.glob('adaptive/round_*/*.json'))
    for path in paths:
        trial = json.loads(path.read_text())
        job = trial['job']
        key = (job['actor_lr'], job['critic_lr'], job['seed'])
        if key in archive:
            raise ValueError(f'Duplicate archived trial: {key}')
        archive[key] = (trial, path.relative_to(PV_DIR))
    return archive


def scenario_bank(power, current, seed):
    curve, voltage = common_draws(power, seed, EVALUATION_SCENARIOS)
    return curve, initial_states(power, current, curve, voltage)


def population_score(actor, power, current, curve, state):
    _, _, fractions, _, _ = rollout(
        actor, state, power, current, curve, clip_voltage=False, steps=EVALUATION_STEPS
    )
    return float(fractions.mean())


def write_records(path, rows):
    with NamedTemporaryFile(mode='w', dir=path.parent, delete=False, newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    Path(file.name).replace(path)


def evaluate(runs, output, *, require_complete):
    torch.set_num_threads(1)
    torch.set_default_device('cpu')
    torch.set_default_dtype(torch.float32)
    power = np.load(PV_DIR / 'power_data.npy')
    current = np.load(PV_DIR / 'current_data.npy')
    curve, state = scenario_bank(power, current, PROBE_SEED)
    validation_curve, validation_state = scenario_bank(power, current, VALIDATION_SEED)
    archive = archive_rows()
    checkpoints = []
    endpoints = []
    checkpoint_file = output / 'checkpoint_scores.csv'
    previous = {}
    if checkpoint_file.is_file():
        with checkpoint_file.open() as file:
            previous = {
                (r['position'], int(r['seed']), int(r['episode']), int(r['snapshot_mtime_ns'])):
                float(r['common_power'])
                for r in csv.DictReader(file) if r.get('snapshot_mtime_ns')
            }

    for position, (actor_lr, critic_lr) in GRID.items():
        for run in sorted((runs / position / CONDITION).glob('seed_*')):
            seed = int(run.name.removeprefix('seed_'))
            result_path = run / 'result.json'
            result = None
            if result_path.is_file():
                try:
                    result = json.loads(result_path.read_text())
                except json.JSONDecodeError:
                    if require_complete:
                        raise
            actor, critic, _ = make_kan([WIDTH], FILTERS, actor_lr, critic_lr, PV_DIR)
            scale_critic_action(critic)
            for path in sorted((run / 'snapshots').glob('*.pt')):
                episode = int(path.stem)
                snapshot_mtime_ns = path.stat().st_mtime_ns
                key = (position, seed, episode, snapshot_mtime_ns)
                final = result is not None and episode == result['episodes']
                if key not in previous or final:
                    try:
                        weights = torch.load(path, weights_only=True)
                    except (EOFError, RuntimeError):
                        if require_complete:
                            raise
                        continue
                    actor.filter_params[:] = weights[0]
                score = (previous[key] if key in previous else
                         population_score(actor, power, current, curve, state))
                checkpoints.append(dict(
                    position=position, actor_lr=actor_lr, critic_lr=critic_lr, seed=seed,
                    episode=episode, common_power=score, evaluation_seed=PROBE_SEED,
                    evaluation_episodes=EVALUATION_SCENARIOS, snapshot_mtime_ns=snapshot_mtime_ns,
                ))
                if not final:
                    continue
                expected = dict(seed=seed, width=WIDTH, filters=FILTERS, actor_lr=actor_lr,
                                critic_lr=critic_lr, critic_action_scale=CRITIC_ACTION_SCALE)
                if any(result.get(k) != v for k, v in expected.items()):
                    raise ValueError(f'Unexpected run settings in {result_path}')
                critic.filter_params[:] = weights[1]
                diagnostics = snapshot_metrics(actor, critic, state, power, current, curve,
                                               action_scale=CRITIC_ACTION_SCALE)
                old, old_path = archive.get((actor_lr, critic_lr, seed), ({}, None))
                endpoints.append(dict(
                    position=position, actor_lr=actor_lr, critic_lr=critic_lr, seed=seed,
                    episodes=episode, actor_parameters=result['actor_parameters'],
                    common_power=score, common_eval_seed=PROBE_SEED,
                    second_bank_power=population_score(actor, power, current,
                                                       validation_curve, validation_state),
                    second_bank_eval_seed=VALIDATION_SEED,
                    local_original_protocol_power=result['historical_evaluation_score'],
                    archived_power=old.get('score'),
                    archived_record=str(old_path) if old_path is not None else '',
                    original_protocol_seed=result['historical_evaluation_seed'],
                    original_protocol_episodes=100,
                    final_action_below_peak=diagnostics['first_action_below_peak'],
                    final_action_above_peak=diagnostics['first_action_above_peak'],
                    final_boundary_fraction=diagnostics['boundary_fraction'],
                    final_q_rmse=diagnostics['q_rmse'],
                    final_weak_dq_da_fraction=diagnostics['weak_dq_da_fraction'],
                ))
    if checkpoints:
        write_records(checkpoint_file, checkpoints)
    if endpoints:
        write_records(output / 'endpoints.csv', endpoints)
    if require_complete:
        keys = {(r['position'], r['seed'], r['episodes']) for r in endpoints}
        expected = {(p, s, 2000) for p in GRID for s in range(3)}
        if keys != expected:
            raise ValueError(f'Unexpected endpoint set: missing {expected - keys}, extra {keys - expected}')
        checkpoints_expected = {(p, s, n) for p, s, _ in expected
                                for n in (5, 10, 20, *range(0, 2001, 100))}
        measured = {(r['position'], r['seed'], r['episode']) for r in checkpoints}
        if measured != checkpoints_expected:
            raise ValueError(f'Checkpoint set is incomplete: {checkpoints_expected - measured}')
        if not all(np.isfinite(r['common_power']) for r in checkpoints):
            raise ValueError('A common-bank checkpoint score is non-finite')
        plot_results(checkpoints, endpoints, output)
    print(f'Scored {len(checkpoints)} checkpoints and {len(endpoints)} finished trials', flush=True)


def plot_results(checkpoints, endpoints, folder):
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'axes.axisbelow': True, 'grid.alpha': .2,
        'legend.frameon': False, 'font.size': 10,
    })
    fig, (curves, scores) = plt.subplots(1, 2, figsize=(13.8, 6), width_ratios=(1.35, 1))
    for index, (position, colour) in enumerate(zip(GRID, COLOURS)):
        traces = {}
        for row in checkpoints:
            if row['position'] == position:
                traces.setdefault(row['seed'], []).append((row['episode'], row['common_power']))
        curves_to_average = []
        for points in traces.values():
            step, power = np.asarray(sorted(points)).T
            curves.plot(step, power, color=colour, alpha=.25, lw=1)
            curves_to_average.append(power)
        curves.plot(step, np.mean(curves_to_average, axis=0), color=colour, lw=2.1,
                    label=LABELS[position])

        paired = sorted((r for r in endpoints if r['position'] == position), key=lambda r: r['seed'])
        primary = np.array([r['common_power'] for r in paired])
        second_bank = np.array([r['second_bank_power'] for r in paired])
        for shift, primary_score, second_score in zip((-.17, 0, .17), primary, second_bank):
            xx = index + shift
            scores.plot([xx, xx], [primary_score, second_score], color=colour, alpha=.55)
            scores.plot(xx, primary_score, 'o', color=colour, ms=6)
            scores.plot(xx, second_score, 'o', color=colour, mfc='white', ms=5)
        scores.plot(index, primary.mean(), 'D', color=colour, mec='white', mew=.7, ms=9)

    curves.set(title='Learning on shared PV scenarios', xlabel='Training episode',
               ylabel='Power as a fraction of the sampled curve peak', ylim=(0, 1.01))
    curves.legend(loc='lower right', fontsize=8)
    scores.set(title='Endpoint scores across three paired seeds', ylabel='Normalised power')
    scores.set_xticks(range(len(GRID)), ['Previous\nbest', 'Actor\nlower', 'Actor\nhigher',
                                           'Critic\nlower', 'Critic\nhigher'])
    for axis in (curves, scores):
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.title.set_fontweight('bold')
    fig.suptitle('Local PhyKAN learning-rate sweep', x=.07, y=.97, ha='left',
                 fontsize=20, fontweight='bold')
    fig.text(.07, .9, '1,800 trainable actor parameters · critic action ÷ 10 · −1 boundary penalty',
             color='#3f4950')
    fig.text(.55, .065, 'Filled circles show the primary bank, open circles the second bank, '
             'and diamonds the primary mean.', fontsize=8)
    fig.tight_layout(rect=(.025, .1, .98, .85), w_pad=2.7)
    for extension in ('png', 'pdf'):
        fig.savefig(folder / f'learning_rate_comparison.{extension}', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=DIRECTORY / 'runs')
    parser.add_argument('--output', type=Path, default=DIRECTORY)
    parser.add_argument('--require-complete', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    evaluate(args.runs, args.output, require_complete=args.require_complete)
