"""Plot matched one-layer scaling after each model family's rate search."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

from plot_ppo_small_model_scaling import DEFAULT_OUTPUT, OUTPUT_GAINS, STYLES


SOURCE = OUTPUT_GAINS / 'Learning_Rate_1L_Comparison' / 'comparison_seed_results.csv'
STEM = 'ppo_cartpole_one_layer_tuning'


def summarise():
    runs = pd.read_csv(SOURCE)
    runs['solved'] = runs['episodes_at_cap'].eq(20)
    runs['evaluated'] = runs['status'].eq('completed')
    # One hidden layer gives six MLP weights/biases per node plus the
    # output bias, or six filter parameters per edge plus the output gains.
    runs['actor_parameters'] = runs['width'].mul(
        runs['family'].map({'Tanh MLP': 6, 'PhyKAN with output gains': 31})
    ) + runs['family'].eq('Tanh MLP').astype(int)
    keys = ['family', 'width', 'actor_parameters', 'setting', 'actor_lr', 'critic_lr']
    groups = runs.groupby(keys, as_index=False)
    for key, group in groups:
        if len(group) != 10 or set(group['seed']) != set(range(10)):
            raise ValueError(f'Expected one entry per seed for {key}')
    if groups.ngroups != 12:
        raise ValueError(f'Expected twelve family/width/settings combinations, found {groups.ngroups}')
    return groups.agg(
        seeds=('seed', 'size'), evaluated_seeds=('evaluated', 'sum'),
        mean_steps=('mean_evaluation_steps', 'mean'), solved_seeds=('solved', 'sum'),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    summary = summarise()
    figure, axes = plt.subplots(1, 2, figsize=(9, 4.4), sharex=True)
    figure.suptitle('One-layer CartPole PPO after learning-rate tuning', fontsize=14, fontweight='bold')
    for family, (colour, marker) in STYLES.items():
        for setting, linestyle in (('Common rates', '--'), ('Tuned rates', '-')):
            rows = summary[(summary['family'] == family) & (summary['setting'] == setting)]
            rows = rows.sort_values('actor_parameters')
            for axis, metric in zip(axes, ('mean_steps', 'solved_seeds'), strict=True):
                axis.plot(rows['actor_parameters'], rows[metric], color=colour, marker=marker,
                          linestyle=linestyle, linewidth=1.6, markersize=5,
                          markerfacecolor=colour if setting == 'Tuned rates' else 'white')
    legend = [
        Line2D([], [], color=colour, marker=marker, label=family)
        for family, (colour, marker) in STYLES.items()
    ]
    legend.extend([
        Line2D([], [], color='0.25', linestyle='--', label='Common rates'),
        Line2D([], [], color='0.25', label='Tuned rates'),
    ])
    figure.legend(handles=legend, loc='upper center', bbox_to_anchor=(0.5, 0.925),
                  ncol=4, frameon=False, fontsize=9)
    axes[0].set_ylim(0, 525)
    axes[0].set_ylabel('Mean evaluation steps')
    axes[1].set_ylim(-0.3, 10.5)
    axes[1].set_yticks(range(0, 11, 2))
    axes[1].set_ylabel('Seeds solved (out of 10)')
    for axis in axes:
        axis.set_xlim(55, 130)
        axis.set_xlabel('Trainable actor network parameters')
        axis.grid(alpha=0.22)
        axis.set_axisbelow(True)
        axis.spines[['top', 'right']].set_visible(False)
    figure.text(
        0.5, 0.036,
        'Common rates are 0.001 for both networks. Tuned rates were selected at the largest size in each family.\n'
        'Each seed trained for 100,000 steps. A solve requires 500 steps in all 20 deterministic evaluations.',
        ha='center', fontsize=8.5,
    )
    figure.tight_layout(rect=(0.015, 0.11, 0.985, 0.85))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_dir / f'{STEM}.csv', index=False)
    figure.savefig(args.output_dir / f'{STEM}.png', dpi=240)
    figure.savefig(args.output_dir / f'{STEM}.pdf')
    plt.close(figure)


if __name__ == '__main__':
    main()
