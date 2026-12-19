"""Complete the local PV rate grid, then sweep widths at its winning rates.

Keep source experiments and archived scores unchanged. See status.json for progress;
running this same driver again skips completed, settings-matched training runs.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
from statistics import mean, stdev
import sys
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent / 'PV_Local_LR_Sweep'
sys.path.insert(0, str(BASELINE))
import run_sweep as runner

ACTOR_RATES = (0.0003, 0.001, 0.003)
CRITIC_RATES = (0.001, 0.003, 0.01)
CORNERS = {
    f'{actor_pos}_{critic_pos}': (a, c)
    for actor_pos, a in (('actor_lower', ACTOR_RATES[0]), ('actor_higher', ACTOR_RATES[-1]))
    for critic_pos, c in (('critic_lower', CRITIC_RATES[0]), ('critic_higher', CRITIC_RATES[-1]))
}
WIDTHS = (2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20)
TUNING_SEEDS = (0, 1, 2)
WIDTH_SEEDS = tuple(range(10, 20))
EPISODES = 2000
EXPECTED_TORCH = '2.9.1+cu128'


def atomic_json(path, obj):
    staging = path.with_suffix('.tmp')
    staging.write_text(json.dumps(obj, indent=2) + '\n')
    staging.replace(path)


def status(output, phase, **fields):
    atomic_json(output / 'status.json', dict(
        phase=phase, updated_utc=datetime.now(timezone.utc).isoformat(), **fields))


def write_csv(path, rows):
    temp = path.with_suffix('.tmp')
    with temp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def candidate_training(job):
    """Reuse the original trainer; scope changes to this independent worker."""
    folder, position, width, rates, seed, episodes = job
    import train as training
    import torch
    from pv_support import MATCHED_VOLTAGE_BOUNDARY_PENALTY

    if str(torch.__version__) != EXPECTED_TORCH:
        raise RuntimeError(f'Unexpected PyTorch version: {torch.__version__}')
    if training.FILTERS != 6 or training.CRITIC_ACTION_SCALE != 10 or MATCHED_VOLTAGE_BOUNDARY_PENALTY != -1:
        raise RuntimeError('PV trainer no longer matches the original sweep')
    training.WIDTH = width
    runner.GRID[position] = rates
    result = runner.run_trial(folder, position, seed, episodes)
    if result['torch_version'] != EXPECTED_TORCH or not math.isfinite(result['historical_evaluation_score']):
        raise RuntimeError('Unexpected runtime or invalid score in trial record')
    return result


def run_batch(jobs, workers, output, phase, **fields):
    done = 0
    status(output, phase, completed=done, expected=len(jobs), **fields)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        futures = {pool.submit(candidate_training, j): j for j in jobs}
        for f in as_completed(futures):
            _, position, width, _, seed, _ = futures[f]
            f.result()
            done += 1
            status(output, phase, completed=done, expected=len(jobs), **fields)
            print(f'{phase}: {done}/{len(jobs)}; {position}, width {width}, seed {seed} finished', flush=True)


def rate_summary(rows):
    expected = {(a, c, s) for a in ACTOR_RATES for c in CRITIC_RATES for s in TUNING_SEEDS}
    index = {}
    for r in rows:
        key = float(r['actor_lr']), float(r['critic_lr']), int(r['seed'])
        if key in index or int(r['episodes']) != EPISODES or int(r['actor_parameters']) != 1800:
            raise ValueError(f'Duplicate or incomparable heatmap endpoint: {key}')
        if (int(r['common_eval_seed']), int(r['second_bank_eval_seed'])) != (41000, 41001):
            raise ValueError(f'Incomparable evaluation banks: {key}')
        index[key] = r
    if set(index) != expected:
        raise ValueError(f'Heatmap endpoints are incomplete: missing {sorted(expected - set(index))}')
    summary = []
    for a in ACTOR_RATES:
        for c in CRITIC_RATES:
            row = [index[(a, c, s)] for s in TUNING_SEEDS]
            primary = [float(x['common_power']) for x in row]
            secondary = [float(x['second_bank_power']) for x in row]
            if not all(math.isfinite(x) for x in primary + secondary):
                raise ValueError('Non-finite heatmap endpoint')
            summary.append(dict(actor_lr=a, critic_lr=c, repeats=len(row),
                                primary_mean=mean(primary), primary_sd=stdev(primary),
                                second_bank_mean=mean(secondary)))
    return summary


def heatmap(summary, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import PercentFormatter
    v = {(j['actor_lr'], j['critic_lr']): j for j in summary}
    grid = np.array([[v[(a, c)]['primary_mean'] for c in CRITIC_RATES] for a in ACTOR_RATES])
    fig, ax = plt.subplots(figsize=(7.1, 5.5), layout='constrained')
    im = ax.imshow(grid, origin='lower', cmap='viridis', vmin=grid.min(), vmax=grid.max())
    ax.set_xticks(range(3), [f'{c:g}' for c in CRITIC_RATES])
    ax.set_yticks(range(3), [f'{a:g}' for a in ACTOR_RATES])
    ax.set(xlabel='Critic learning rate', ylabel='Actor learning rate', title='PV PhyKAN: learning-rate heatmap')
    for i, a in enumerate(ACTOR_RATES):
        for j, c in enumerate(CRITIC_RATES):
            x = v[(a, c)]
            rgba = im.cmap(im.norm(grid[i, j]))
            luminance = sum(w * q for w, q in zip((.2126, .7152, .0722), rgba))
            ax.text(j, i, f"{100*x['primary_mean']:.2f}%\n\u00b1{100*x['primary_sd']:.2f} pp",
                    ha='center', va='center', color='black' if luminance > .55 else 'white')
    cbar = fig.colorbar(im, ax=ax, format=PercentFormatter(1))
    cbar.set_label('Mean power relative to the curve peak')
    fig.supxlabel('Mean \u00b1 sample SD, 3 matched seeds per cell; 2,000 episodes\n'
                  'Width 20, 6 filters per edge; critic action \u00f7 10; boundary penalty \u22121', fontsize=9)
    for ext in ('png', 'pdf'):
        fig.savefig(output / f'pv_lr_heatmap.{ext}', dpi=200)
    plt.close(fig)


def width_scores(output, best):
    import analyse_sweep as analysis
    import numpy as np
    import torch
    from train import CRITIC_ACTION_SCALE, FILTERS, make_kan, scale_critic_action

    torch.set_num_threads(1)
    torch.set_default_device('cpu')
    torch.set_default_dtype(torch.float32)
    power = np.load(runner.PV_DIR / 'power_data.npy')
    current = np.load(runner.PV_DIR / 'current_data.npy')
    banks = [analysis.scenario_bank(power, current, s) for s in
             (analysis.PROBE_SEED, analysis.VALIDATION_SEED)]
    rows = []
    a, c = best['actor_lr'], best['critic_lr']
    for width in WIDTHS:
        for seed in WIDTH_SEEDS:
            trial = output / 'width_runs' / f'width_{width}' / runner.CONDITION / f'seed_{seed}'
            result = json.loads((trial / 'result.json').read_text())
            check = dict(seed=seed, width=width, actor_lr=a, critic_lr=c,
                         filters=6, episodes=EPISODES, critic_action_scale=10)
            if any(result[k] != v for k, v in check.items()):
                raise ValueError(f'Mismatched manifest: width {width}, seed {seed}')
            actor, critic, _ = make_kan([width], FILTERS, a, c, runner.PV_DIR)
            scale_critic_action(critic)
            snapshot = trial / 'snapshots' / f'{EPISODES:04d}.pt'
            weights = torch.load(snapshot, weights_only=True)
            actor.filter_params[:] = weights[0]
            scores = [analysis.population_score(actor, power, current, curve, state)
                      for curve, state in banks]
            if not all(math.isfinite(score) for score in scores):
                raise ValueError(f'Non-finite width score: {width}, seed {seed}')
            rows.append(dict(width=width, seed=seed, actor_parameters=result['actor_parameters'],
                             actor_lr=a, critic_lr=c, episodes=EPISODES, common_power=scores[0],
                             second_bank_power=scores[1],
                             original_protocol_power=result['historical_evaluation_score']))
    write_csv(output / 'width_endpoints.csv', rows)
    summary = []
    for width in WIDTHS:
        reps = [r for r in rows if r['width'] == width]
        pv = [r['common_power'] for r in reps]
        summary.append(dict(width=width, repeats=len(reps), actor_parameters=reps[0]['actor_parameters'],
                            mean_power=mean(pv), sample_sd=stdev(pv),
                            second_bank_mean=mean(r['second_bank_power'] for r in reps)))
    write_csv(output / 'width_summary.csv', summary)


def main(output, workers, smoke):
    runner.verify_grid()
    output.mkdir(parents=True, exist_ok=True)
    if smoke:
        p, rates = next(iter(CORNERS.items()))
        for position, w, seed in ((p, 20, 0), ('width_2', 2, 10)):
            r = candidate_training((output, position, w, rates, seed, 1))
            assert r['width'] == w and r['seed'] == seed
            assert (output / position / runner.CONDITION / f'seed_{seed}' / 'snapshots' / '0001.pt').is_file()
        print('Smoke tests passed for one corner and one new width.')
        return
    if len(read_csv(BASELINE / 'endpoints.csv')) != 15:
        raise ValueError('The original five settings do not contain 15 endpoints')
    corner_jobs = [(output / 'corner_runs', p, 20, k, s, EPISODES)
                   for p, k in CORNERS.items() for s in TUNING_SEEDS]
    run_batch(corner_jobs, workers, output, 'training_heatmap_corners')
    for seed in TUNING_SEEDS:
        def training_draws(directory, position):
            trial = directory / position / runner.CONDITION / f'seed_{seed}' / 'training.csv'
            return [(x['episode'], x['curve'], x['start_voltage']) for x in read_csv(trial)]
        expected_draws = training_draws(BASELINE / 'runs', 'center')
        if len(expected_draws) != EPISODES or any(
                training_draws(output / 'corner_runs', position) != expected_draws for position in CORNERS):
            raise ValueError(f'Training curve and start sequence mismatch for seed {seed}')
    status(output, 'scoring_heatmap')
    import analyse_sweep as analysis
    # The old and new scores are computed by the same evaluator.
    analysis.GRID = CORNERS
    corner_evaluation = output / 'corners'
    corner_evaluation.mkdir(exist_ok=True)
    analysis.evaluate(output / 'corner_runs', corner_evaluation, require_complete=False)
    baseline = [dict(r, source='original_local_sweep') for r in read_csv(BASELINE / 'endpoints.csv')]
    corners = [dict(r, source='new_local_corner') for r in read_csv(corner_evaluation / 'endpoints.csv')]
    rows = baseline + corners
    summary = rate_summary(rows)
    write_csv(output / 'heatmap_endpoints.csv', rows)
    write_csv(output / 'heatmap_summary.csv', summary)
    heatmap(summary, output)
    best = max(summary, key=lambda r: r['primary_mean'])
    atomic_json(output / 'heatmap_winner.json', best)
    rates = best['actor_lr'], best['critic_lr']
    width_jobs = [(output / 'width_runs', f'width_{w}', w, rates, s, EPISODES)
                  for w in WIDTHS for s in WIDTH_SEEDS]
    run_batch(width_jobs, workers, output, 'training_width_sweep', winning_rates=best)
    status(output, 'scoring_width_sweep', winning_rates=best)
    width_scores(output, best)
    status(output, 'complete', heatmap_runs=len(rows), width_runs=len(width_jobs), winning_rates=best)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=HERE)
    p.add_argument('--workers', type=int, default=10)
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    if args.workers < 1:
        p.error('workers must be positive')
    try:
        main(args.output, args.workers, args.smoke)
    except Exception as e:
        if not args.smoke:
            status(args.output, 'failed', error=f'{type(e).__name__}: {e}')
        raise
