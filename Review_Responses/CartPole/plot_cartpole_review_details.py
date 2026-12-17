"""Plot the run-level DDPG and PPO comparisons cited in the review summary."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from plot_ddpg_parameter_scaling import (
    KAN_2_WIDTHS,
    peak_filtered_trial_length,
)


ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / 'figures'
RESULTS = ROOT / 'PhyKAN_2filt'
PHYKAN = '#007867'
MLP = '#315a96'
POINTS = '#5f6c7b'


def draw_runs(axis, position, values, colour):
    offsets = np.linspace(-0.16, 0.16, len(values))
    axis.scatter(position + offsets, values, s=23, color=colour, alpha=0.65, zorder=3)
    axis.hlines(np.mean(values), position - 0.23, position + 0.23,
                color='#1f2937', linewidth=2, zorder=4)


def plot_ddpg_repeats():
    fig, axis = plt.subplots(figsize=(8.5, 3.8), layout='constrained')
    labels = []
    for position, width in enumerate(KAN_2_WIDTHS):
        values = np.asarray([
            peak_filtered_trial_length(
                RESULTS / 'DDPG_Results'
                / f'Trial Lengths, CartPole 2filt Continous, N={width}, Run={run}.npy'
            )
            for run in range(10)
        ])
        draw_runs(axis, position, values, PHYKAN)
        labels.append(f'{width}\n{np.count_nonzero(values >= 498)}/10')
    axis.axhline(498, color=POINTS, linestyle='--', linewidth=1, label='Within one step of legacy cap')
    axis.set_xticks(range(len(labels)), labels)
    axis.set(xlabel='Hidden width and near-cap runs', ylabel='Peak smoothed episode length',
             ylim=(0, 525), title='Two-filter PhyKAN DDPG across ten training runs per width')
    axis.legend(frameon=False, loc='lower right')
    axis.grid(axis='y', alpha=0.2)
    fig.savefig(FIGURES / 'ddpg_two_filter_repeats.png', dpi=200)
    plt.close(fig)


def plot_ppo_small_policies():
    sweep = pd.read_csv(FIGURES / 'ppo_cartpole_seed_results.csv')
    swap = pd.read_csv(RESULTS / 'PPO_Results' / 'Critic_Swap' / 'seed_results.csv')
    fig, (sweep_axis, swap_axis) = plt.subplots(1, 2, figsize=(10, 4.5), layout='constrained')
    for offset, series, widths, label, colour in (
        (-0.17, 'PhyKAN actor / PhyKAN critic', (2, 3, 4), 'PhyKAN', PHYKAN),
        (0.17, 'MLP actor / MLP critic', (6, 8, 11), 'Tanh MLP', MLP),
    ):
        grouped = sweep[(sweep['series'] == series) & sweep['width'].isin(widths)]
        solved = grouped['capped_episode_count'].eq(20).groupby(grouped['width']).sum()
        bars = sweep_axis.bar(np.arange(len(widths)) + offset, solved, 0.31,
                              color=colour, label=label)
        sweep_axis.bar_label(bars, padding=3)
    sweep_axis.set_xticks(range(3), ['108 / 121', '198 / 193', '312 / 331'])
    sweep_axis.set(xlabel='Actor parameters (PhyKAN / MLP)', ylabel='Solved training runs',
                   ylim=(0, 12), title='Small three-layer policies')
    sweep_axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    sweep_axis.legend(frameon=False, loc='upper center', ncols=2)
    sweep_axis.grid(axis='y', alpha=0.2)

    labels = []
    for position, (actor, critic) in enumerate((('kan', 'kan'), ('kan', 'mlp'), ('mlp', 'kan'), ('mlp', 'mlp'))):
        rows = swap[(swap['actor'] == actor) & (swap['critic'] == critic)]
        values = rows['mean_evaluation_upright_transitions'].to_numpy()
        solved = rows['capped_evaluation_episodes'].eq(20).sum()
        draw_runs(swap_axis, position, values, PHYKAN if actor == 'kan' else MLP)
        names = {'kan': 'PhyKAN', 'mlp': 'MLP'}
        labels.append(f'{names[actor]} / {names[critic]}\n{solved}/{len(rows)}')
    swap_axis.set_xticks(range(len(labels)), labels, fontsize=9)
    swap_axis.set(xlabel='Actor / critic and solved runs', ylabel='Mean evaluation episode length',
                  ylim=(0, 530), title='Critic swap near 200 parameters per network')
    swap_axis.grid(axis='y', alpha=0.2)
    fig.savefig(FIGURES / 'ppo_small_policies_and_critic_swap.png', dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    plot_ddpg_repeats()
    plot_ppo_small_policies()
