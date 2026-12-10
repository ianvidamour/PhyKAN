"""Summarise paired width-3 PhyKAN PPO critic tuning runs."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cartpole_support import MAX_EPISODE_STEPS


DEFAULT_RESULTS = Path(__file__).resolve().parent / 'PPO_Results' / 'Value_Scale'
SCALES = (1, 16)
COLOURS = ('#007A3D', '#1F77B4')
SEEDS = range(10)
TRAINING_STEPS = 100_000
SUMMARY_INTERVAL = 10_000


def load_results(root, scales=SCALES):
    rows, probes, rollouts = [], [], []
    for scale in scales:
        for seed in SEEDS:
            folder = root / f'Scale={scale}, Seed={seed}'
            if (folder / 'completed.txt').read_text().strip() != f'{TRAINING_STEPS} steps':
                raise ValueError(f'Unexpected training budget in {folder}')
            suffix = f'N=3, Seed={seed}'
            training = np.load(folder / f'PPO Training Trial Lengths, {suffix}.npy', allow_pickle=False)
            evaluation = np.load(folder / f'PPO Evaluation Trial Lengths, {suffix}.npy', allow_pickle=False)
            first_capped = np.flatnonzero(training == MAX_EPISODE_STEPS)
            run_probes = pd.read_csv(folder / 'value_probes.csv')
            run_rollouts = pd.read_csv(folder / 'rollout_metrics.csv')
            if run_probes['steps'].iloc[-1] != TRAINING_STEPS or run_rollouts['steps'].iloc[-1] != TRAINING_STEPS:
                raise ValueError(f'Missing terminal diagnostics in {folder}')
            final_probe = run_probes.iloc[-1]
            rows.append({
                'value_scale': scale,
                'seed': seed,
                'capped_evaluation_episodes': (evaluation == MAX_EPISODE_STEPS).sum(),
                'mean_evaluation_duration': evaluation.mean(),
                'first_capped_training_episode_end_step': (
                    np.cumsum(training)[first_capped[0]] if first_capped.size else np.nan
                ),
                'final_probe_value_mean': final_probe['value_mean'],
                'final_probe_return_mean': final_probe['return_mean'],
                'final_probe_value_rmse': final_probe['value_rmse'],
                'final_action_std': final_probe['action_std'],
            })
            probes.append(run_probes.assign(value_scale=scale, seed=seed))
            rollouts.append(run_rollouts.assign(value_scale=scale, seed=seed))
    return pd.DataFrame(rows), pd.concat(probes), pd.concat(rollouts)


def plot_interval(axis, grouped, colour):
    median = grouped.median()
    axis.plot(median.index, median, color=colour)
    axis.fill_between(median.index, grouped.quantile(0.25), grouped.quantile(0.75),
                      color=colour, alpha=0.15)


def plot_results(summary, probes, rollouts, output, *, group_key, group_label):
    figure, axes = plt.subplots(2, 2, figsize=(9.5, 6.0), sharex=True, layout='constrained')
    attainment, calibration, error, advantage = axes.ravel()
    for setting, colour in zip(sorted(summary[group_key].unique()), COLOURS, strict=True):
        first_capped = summary.loc[summary[group_key] == setting,
                                   'first_capped_training_episode_end_step'].dropna().sort_values()
        steps = np.r_[0, first_capped, TRAINING_STEPS]
        counts = np.r_[np.arange(len(first_capped) + 1), len(first_capped)]
        attainment.step(steps, counts, where='post', color=colour, label=f'{group_label} {setting:g}')

        grouped_probes = probes[probes[group_key] == setting].groupby('probe_step')
        calibration_means = grouped_probes[['value_mean', 'return_mean']].mean()
        calibration.plot(calibration_means.index, calibration_means['value_mean'], color=colour)
        calibration.plot(calibration_means.index, calibration_means['return_mean'],
                         color=colour, linestyle='--')
        plot_interval(error, grouped_probes['value_rmse'], colour)

        group_rollouts = rollouts[rollouts[group_key] == setting].copy()
        group_rollouts['bin_end'] = np.ceil(group_rollouts['steps'] / SUMMARY_INTERVAL) * SUMMARY_INTERVAL
        seed_sd = group_rollouts.groupby(['seed', 'bin_end'])['raw_advantage_sd'].mean()
        plot_interval(advantage, seed_sd.groupby('bin_end'), colour)

    attainment.set_ylabel('Seeds with a capped training episode')
    attainment.set_ylim(0, len(SEEDS) + 0.4)
    calibration.set_ylabel('Mean discounted reward')
    calibration.set_title('Critic predictions (solid) and sampled returns (dashed)', fontsize=9)
    error.set_ylabel('Probe value RMSE\n(discounted reward)')
    advantage.set_ylabel('Raw advantage SD\n(discounted reward)')
    for axis in axes.ravel():
        axis.set_xticks([0, 25_000, 50_000, 75_000, 100_000], labels=['0', '25k', '50k', '75k', '100k'])
        axis.grid(alpha=0.2)
        axis.spines[['top', 'right']].set_visible(False)
    for axis in axes[1]:
        axis.set_xlabel('Training transitions')
    handles, labels = attainment.get_legend_handles_labels()
    figure.legend(handles, labels, loc='outside lower center', ncols=2, frameon=False)
    figure.savefig(output, dpi=240)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=DEFAULT_RESULTS)
    parser.add_argument('--critic-lr-results-dir', type=Path,
                        help='Compare width-3 runs at value scale 16 and critic learning rates 0.001 and 0.002')
    args = parser.parse_args()
    if args.critic_lr_results_dir is None:
        summary, probes, rollouts = load_results(args.results_dir)
        summary.to_csv(args.results_dir / 'seed_results.csv', index=False)
        plot_results(summary, probes, rollouts, args.results_dir / 'ppo_value_scale.png',
                     group_key='value_scale', group_label='Value scale')
        return

    control = load_results(args.results_dir, scales=(16,))
    tuned = load_results(args.critic_lr_results_dir, scales=(16,))
    summary, probes, rollouts = (
        pd.concat((original.assign(critic_lr=0.001), updated.assign(critic_lr=0.002)))
        for original, updated in zip(control, tuned, strict=True)
    )
    summary.to_csv(args.critic_lr_results_dir / 'seed_results.csv', index=False)
    plot_results(summary, probes, rollouts, args.critic_lr_results_dir / 'ppo_critic_lr.png',
                 group_key='critic_lr', group_label='Critic learning rate')


if __name__ == '__main__':
    main()
