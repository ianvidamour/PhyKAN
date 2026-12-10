"""Evaluate saved actors under fixed noise and compare initial-noise sweep runs."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import KAN_CartPole_continuous_PPO as ppo
from diagnose_ppo_critic import rollout
from run_ppo_action_noise import (
    DEFAULT_OUTPUT, INITIAL_STDS, SEEDS, TRAINING_STEPS, run_folder,
)


CONTROL_STD = 0.60
DEFAULT_CONTROL = DEFAULT_OUTPUT.with_name('Value_Scale')
EVALUATION_NOISE = (0.0, 0.05, 0.10, 0.15)
EVALUATION_STARTS = 20
NOISY_REPEATS = 8


def control_folder(root, seed):
    return root / f'Scale=16, Seed={seed}'


def fixed_noise_evaluation(control, output):
    """Compare each frozen actor on matched states and random draws."""
    torch.set_num_threads(1)
    low = np.load(DEFAULT_OUTPUT.parent.parent / 'LowFilterVals.npy', allow_pickle=False)
    high = np.load(DEFAULT_OUTPUT.parent.parent / 'HighFilterVals.npy', allow_pickle=False)
    env = ppo.CartpoleEnvironment()
    rows = []
    for seed in SEEDS:
        folder = control_folder(control, seed)
        suffix = f'N=3, Seed={seed}'
        checkpoint = torch.load(folder / f'PPO Networks, {suffix}.pt', map_location='cpu', weights_only=True)
        actor = ppo.PhyKAN_actor(checkpoint['shape'], checkpoint['filters_per_unit'], low, high)
        with torch.no_grad():
            for parameter, saved in zip(actor.filter_params, checkpoint['actor_filters'], strict=True):
                parameter.copy_(saved)
        rng = np.random.RandomState(seed + 1)
        starts = 0.1 * (rng.random_sample((EVALUATION_STARTS, 4)) - 0.5)
        for noise in EVALUATION_NOISE:
            repeats = NOISY_REPEATS if noise else 1
            trajectories = rollout(env, actor, np.repeat(starts, repeats, axis=0), noise,
                                   np.random.default_rng(2029 + seed), record_states=True)
            lengths = np.array([len(states) for states in trajectories])
            if noise == 0:
                reference = np.load(folder / f'PPO Evaluation Trial Lengths, {suffix}.npy', allow_pickle=False)
                np.testing.assert_array_equal(lengths, reference, err_msg=f'Seed {seed} at zero noise')
            rows.append({
                'seed': seed, 'evaluation_action_std': noise, 'episodes': len(lengths),
                'mean_evaluation_duration': lengths.mean(),
                'fraction_capped': (lengths == ppo.MAX_EPISODE_STEPS).mean(),
            })
    pd.DataFrame(rows).to_csv(output / 'fixed_noise_evaluation.csv', index=False)


def load_training_results(control, output):
    rows = []
    initial_stds = sorted((*INITIAL_STDS, CONTROL_STD))
    for initial_std in initial_stds:
        for seed in SEEDS:
            folder = (control_folder(control, seed) if initial_std == CONTROL_STD
                      else run_folder(output, initial_std, seed))
            metrics = training_metrics(folder, seed, initial_std)
            rows.append({'initial_action_std': initial_std, **metrics})
    return pd.DataFrame(rows)


def training_metrics(folder, seed, initial_std):
    if (folder / 'completed.txt').read_text().strip() != f'{TRAINING_STEPS} steps':
        raise ValueError(f'Unexpected training budget in {folder}')
    suffix = f'N=3, Seed={seed}'
    training = np.load(folder / f'PPO Training Trial Lengths, {suffix}.npy', allow_pickle=False)
    evaluation = np.load(folder / f'PPO Evaluation Trial Lengths, {suffix}.npy', allow_pickle=False)
    first_cap = np.flatnonzero(training == ppo.MAX_EPISODE_STEPS)
    probes = pd.read_csv(folder / 'value_probes.csv')
    if probes['steps'].iloc[-1] != TRAINING_STEPS or not np.isclose(probes['action_std'].iloc[0], initial_std):
        raise ValueError(f'Mismatched action-noise setting or budget in {folder}')
    return {
        'seed': seed,
        'capped_evaluation_episodes': (evaluation == ppo.MAX_EPISODE_STEPS).sum(),
        'mean_evaluation_duration': evaluation.mean(),
        'first_capped_training_episode_end_step': (
            np.cumsum(training)[first_cap[0]] if first_cap.size else np.nan
        ),
        'final_action_std': probes['action_std'].iloc[-1],
        'final_probe_value_rmse': probes['value_rmse'].iloc[-1],
    }


def plot_sweep(results, output, *, setting='initial_action_std', legend='Initial action SD',
               xlabel='Initial pre-tanh action SD'):
    figure, (attainment, evaluation) = plt.subplots(1, 2, figsize=(9.5, 4.0), layout='constrained')
    colours = ('#8B5BBA', '#1F77B4', '#007A3D', '#D95F02')
    evaluation.axhline(ppo.MAX_EPISODE_STEPS, color='0.65', linestyle='--', linewidth=1)
    groups = results.groupby(setting)
    for (value, group), colour in zip(groups, colours[:len(groups)], strict=True):
        first = group['first_capped_training_episode_end_step'].dropna().sort_values()
        attainment.step(np.r_[0, first, TRAINING_STEPS], np.r_[np.arange(len(first) + 1), len(first)],
                        where='post', color=colour, label=f'{value:.2f}')
        jitter = np.linspace(-0.028, 0.028, len(group))
        duration = group['mean_evaluation_duration']
        evaluation.scatter(value + jitter, duration, s=20, color=colour, alpha=0.75)
        evaluation.plot(value, duration.mean(), 'D', color=colour, markersize=6)
        fully_capped = (group['capped_evaluation_episodes'] == EVALUATION_STARTS).sum()
        evaluation.text(value, 523, f'{fully_capped}/{len(group)}', ha='center', va='center')
    attainment.set_xlabel('Training transitions')
    attainment.set_ylabel('Seeds with a capped training episode')
    attainment.set_xticks([0, 25_000, 50_000, 75_000, 100_000], labels=['0', '25k', '50k', '75k', '100k'])
    attainment.set_ylim(0, len(SEEDS) + 0.4)
    attainment.legend(title=legend, frameon=False, loc='lower right')
    ticks = sorted(results[setting].unique())
    evaluation.set_xticks(ticks, labels=[f'{value:.2f}' for value in ticks])
    evaluation.set_xlabel(xlabel)
    evaluation.set_ylabel('Mean evaluation duration (transitions)')
    evaluation.set_ylim(0, 548)
    for axis in (attainment, evaluation):
        axis.grid(alpha=0.18)
        axis.spines[['top', 'right']].set_visible(False)
    figure.savefig(output, dpi=240)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('analysis', choices=('fixed', 'sweep'))
    parser.add_argument('--control-dir', type=Path, default=DEFAULT_CONTROL)
    parser.add_argument('--results-dir', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.analysis == 'fixed':
        args.results_dir.mkdir(parents=True, exist_ok=True)
        fixed_noise_evaluation(args.control_dir, args.results_dir)
    else:
        results = load_training_results(args.control_dir, args.results_dir)
        results.to_csv(args.results_dir / 'seed_results.csv', index=False)
        plot_sweep(results, args.results_dir / 'ppo_initial_action_noise.png')


if __name__ == '__main__':
    main()
