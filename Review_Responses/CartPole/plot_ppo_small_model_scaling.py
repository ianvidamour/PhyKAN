"""Compare small PhyKAN and Tanh MLP PPO models by depth and actor size."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import torch

from plot_ppo_parameter_scaling import DEFAULT_OUTPUT, evaluation_row


RESULTS = Path(__file__).resolve().parent / 'PhyKAN_2filt' / 'PPO_Results'
OUTPUT_GAINS = RESULTS / 'OutputGains'
BROAD_SWEEP = OUTPUT_GAINS / 'Learning_Rate_Broad'
MLP_WIDTHS = {1: (10, 15, 20), 2: (6, 9, 12), 3: (6, 8, 11)}
KAN_WIDTHS = (2, 3, 4)
DEFAULT_RATES = (0.001, 0.001)
SEEDS = set(range(10))
STEM = 'ppo_cartpole_small_model_scaling'
STYLES = {
    'Tanh MLP': ('#22649a', 'o'),
    'PhyKAN with output gains': ('#b74818', 's'),
}


def checkpoint_row(folder, family, depth, width, seed, rates, setting):
    """Evaluate one saved seed and count actor parameters from its tensors."""
    has_gains = family == 'PhyKAN with output gains'
    variant = 'Output Gains, ' if has_gains else ''
    suffix = f'{variant}N={width}, Seed={seed}'
    checkpoint = torch.load(folder / f'PPO Networks, {suffix}.pt', weights_only=True)
    shape = [4] + [width] * depth + [1]
    if checkpoint['shape'] != shape or checkpoint['critic_shape'] != shape:
        raise ValueError(f'Unexpected actor or critic shape in {folder}')
    if checkpoint['steps'] != 100_000 or checkpoint['value_scale'] != 1:
        raise ValueError(f'Unexpected training budget or critic value scale in {folder}')
    for network, rate in zip(('actor', 'critic'), rates, strict=True):
        groups = checkpoint[f'{network}_optimizer']['param_groups']
        if {group['lr'] for group in groups} != {rate}:
            raise ValueError(f'Unexpected {network} learning rate in {folder}')
    if ('actor_output_gains' in checkpoint) != has_gains:
        raise ValueError(f'Unexpected output gain setting in {folder}')

    parameters = sum(tensor.numel() for tensor in checkpoint['actor_filters'])
    if has_gains:
        parameters += checkpoint['actor_output_gains'].numel()
    evaluation = folder / f'PPO Evaluation Trial Lengths, {suffix}.npy'
    row = evaluation_row(evaluation, family, width, seed, parameters)
    return {
        'hidden_layers': depth,
        'rate_setting': setting,
        'actor_lr': rates[0],
        'critic_lr': rates[1],
        **row,
        'solved': row['capped_episode_count'] == row['evaluation_episode_count'],
    }


def collect_data():
    rows = []
    for depth, mlp_widths in MLP_WIDTHS.items():
        suffix = '' if depth == 3 else f'_{depth}L'
        for family, directory, widths in (
            ('Tanh MLP', RESULTS / f'MLP_Sweep{suffix}', mlp_widths),
            ('PhyKAN with output gains', OUTPUT_GAINS / f'Sweep{suffix}', KAN_WIDTHS),
        ):
            for marker in sorted(directory.glob('*/completed.json')):
                metadata = json.loads(marker.read_text())
                width = metadata['width']
                if width in widths:
                    rows.append(checkpoint_row(
                        marker.parent, family, depth, width, metadata['seed'],
                        DEFAULT_RATES, 'Common rates',
                    ))

    with (BROAD_SWEEP / 'optimised_settings.csv').open(newline='') as file:
        selected = list(csv.DictReader(file))
    for row in selected:
        depth = int(row['hidden_layers'])
        width = int(row['width'])
        rates = float(row['actor_lr']), float(row['critic_lr'])
        if rates == DEFAULT_RATES:
            continue
        with (BROAD_SWEEP / f'{depth}L' / 'seed_results.csv').open(newline='') as file:
            for record in csv.DictReader(file):
                if (float(record['actor_lr']), float(record['critic_lr'])) != rates:
                    continue
                seed = int(record['seed'])
                rows.append(checkpoint_row(
                    OUTPUT_GAINS / record['path'], 'PhyKAN with output gains',
                    depth, width, seed, rates, 'Tuned PhyKAN',
                ))
    return pd.DataFrame(rows)


def summarise(data):
    group_keys = [
        'hidden_layers', 'series', 'rate_setting', 'width', 'parameter_count',
        'actor_lr', 'critic_lr',
    ]
    expected_groups = 2 * len(KAN_WIDTHS) * len(MLP_WIDTHS) + 2
    groups = data.groupby(group_keys, as_index=False)
    if groups.ngroups != expected_groups:
        raise ValueError(f'Expected {expected_groups} model settings, found {groups.ngroups}')
    for key, runs in groups:
        if len(runs) != len(SEEDS) or set(runs['seed']) != SEEDS:
            raise ValueError(f'Expected one completed run per seed for {key}')
    return groups.agg(
        seeds=('seed', 'size'),
        mean_evaluation_steps=('mean_upright_duration', 'mean'),
        seed_sd_evaluation_steps=('mean_upright_duration', 'std'),
        solved_seeds=('solved', 'sum'),
    )


def plot(data, summary, output_dir):
    figure, axes = plt.subplots(2, 3, figsize=(11.2, 6.7), sharex=True, sharey='row')
    figure.suptitle('Small CartPole PPO models by trainable actor size', fontsize=15, fontweight='bold')
    legend = [
        Line2D([], [], color=colour, marker=marker, label=family)
        for family, (colour, marker) in STYLES.items()
    ]
    legend.append(Line2D([], [], color=STYLES['PhyKAN with output gains'][0], marker='D',
                         markerfacecolor='white', linestyle='none', label='Tuned PhyKAN'))
    figure.legend(handles=legend, loc='upper center', bbox_to_anchor=(0.5, 0.94),
                  ncol=3, frameon=False)

    rng = np.random.default_rng(20261215)
    for depth, (mean_axis, solve_axis) in enumerate(axes.T, start=1):
        mean_axis.set_title(f'{depth} hidden layer' + ('s' if depth > 1 else ''), fontsize=12)
        for family, (colour, marker) in STYLES.items():
            rows = summary[(summary['hidden_layers'] == depth) & (summary['series'] == family)]
            common = rows[rows['rate_setting'] == 'Common rates'].sort_values('parameter_count')
            common_seeds = data[(data['hidden_layers'] == depth) & (data['series'] == family)
                                & (data['rate_setting'] == 'Common rates')]
            jitter = rng.uniform(-2.0, 2.0, len(common_seeds))
            mean_axis.scatter(common_seeds['parameter_count'] + jitter,
                              common_seeds['mean_upright_duration'], color=colour,
                              s=13, alpha=0.28, linewidths=0)
            for axis, metric in ((mean_axis, 'mean_evaluation_steps'), (solve_axis, 'solved_seeds')):
                axis.plot(common['parameter_count'], common[metric], marker=marker,
                          color=colour, linewidth=1.5, markersize=4.5)
                tuned = rows[rows['rate_setting'] == 'Tuned PhyKAN']
                if not tuned.empty:
                    axis.scatter(tuned['parameter_count'], tuned[metric], marker='D', s=45,
                                 facecolor='white', edgecolor=colour, linewidth=1.5, zorder=4)
        mean_axis.set_ylim(0, 525)
        solve_axis.set_ylim(-0.35, 10.55)
        solve_axis.set_yticks(range(0, 11, 2))
        solve_axis.set_xlim(49, 344)
        solve_axis.set_xticks(range(50, 351, 50))
        solve_axis.set_xlabel('Trainable actor parameters')
        for axis in (mean_axis, solve_axis):
            axis.grid(alpha=0.22)
            axis.set_axisbelow(True)
            axis.spines[['top', 'right']].set_visible(False)
    axes[0, 0].set_ylabel('Mean evaluation steps')
    axes[1, 0].set_ylabel('Seeds solved (out of 10)')
    figure.text(
        0.5, 0.036,
        'Filled markers use actor and critic rates of 0.001. Faint dots show seed means; '
        'outlined diamonds show separately tuned PhyKAN settings.\n'
        'Each seed trained for 100,000 steps. A solve requires 500 steps in all 20 deterministic evaluations.',
        ha='center', fontsize=9,
    )
    figure.tight_layout(rect=(0.02, 0.09, 0.99, 0.875))
    figure.savefig(output_dir / f'{STEM}.png', dpi=240)
    figure.savefig(output_dir / f'{STEM}.pdf')
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = collect_data()
    summary = summarise(data)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_dir / f'{STEM}.csv', index=False)
    plot(data, summary, args.output_dir)


if __name__ == '__main__':
    main()
