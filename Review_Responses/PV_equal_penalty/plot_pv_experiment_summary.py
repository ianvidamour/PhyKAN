#!/usr/bin/env python3
"""Build the supporting figures for PV_Experiment_Summary.md."""

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

from pv_support import KAN_NETWORK_WIDTHS, MLP_NETWORK_WIDTHS


ROOT = Path(__file__).resolve().parent
HPC = ROOT / 'HPC_Data'
TUNING = HPC / 'Hyperparameter_Tuning'
SWEEP = TUNING / 'KANs' / 'Architecture_Sweep'
FIGURES = ROOT / 'summary_figures'
PHYKAN = '#176650'
MLP = '#76509c'
CLIPPED = '#5f6b7a'
INK = '#182636'

sys.path.insert(0, str(ROOT / 'PV_LR_Tuning'))
from run_pv_lr_followups import MODELS, actor_parameters


def scores(path):
    return 100 * np.load(path)


def read_json(path):
    return json.loads(path.read_text())


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=180, facecolor='white')
    plt.close(fig)


def power_axis(ax):
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.set_ylabel('Power relative to curve peak')
    ax.grid(axis='y', alpha=0.22)
    ax.set_axisbelow(True)


def parameter_axis(ax):
    ax.set_xscale('log')
    ax.set_xlabel('Trainable actor parameters')


def setup_plotting():
    plt.rcParams.update({
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.titlelocation': 'left',
        'axes.titleweight': 'bold',
        'text.color': INK,
        'axes.labelcolor': INK,
        'font.size': 10,
        'axes.titlesize': 12,
        'legend.frameon': False,
        'savefig.bbox': 'tight',
    })
    FIGURES.mkdir(exist_ok=True)


def score_series(ax, x, values, colour, label):
    means = values.mean(axis=1)
    sd = values.std(axis=1, ddof=1)
    ax.fill_between(x, means - sd, means + sd, color=colour, alpha=0.12, linewidth=0)
    ax.plot(x, means, marker='o', markersize=4, color=colour, label=label)


def plot_historical_comparisons():
    kan_minus_one = scores(ROOT / 'PV_KAN_scores.npy')
    mlp_minus_one = scores(ROOT / 'PV_MLP_Matched_Penalty_scores.npy')
    kan_x = [actor_parameters(1, 6, width) for width in KAN_NETWORK_WIDTHS]
    mlp_x = [actor_parameters(2, None, width) for width in MLP_NETWORK_WIDTHS]

    fig, (ax, depth_ax) = plt.subplots(1, 2, figsize=(11.5, 4.4), layout='constrained')
    score_series(ax, kan_x, kan_minus_one, PHYKAN, 'PhyKAN')
    score_series(ax, mlp_x, mlp_minus_one, MLP, 'Two-layer MLP')
    parameter_axis(ax)
    power_axis(ax)
    ax.set(title='A   Historical fixed rates with a −1 penalty', ylim=(0, 103))
    ax.legend(loc='lower right')

    ax = depth_ax
    for depth, color in ((1, PHYKAN), (2, '#25759b')):
        x = [actor_parameters(depth, 2, width) for width in KAN_NETWORK_WIDTHS]
        values = scores(SWEEP / f'{depth}L_2filt' / 'scores.npy')
        score_series(ax, x, values, color, f'{depth} hidden layer' + ('s' if depth == 2 else ''))
    for budget in (300, 600):
        ax.axvline(budget, color=CLIPPED, lw=0.9, linestyle=':')
    parameter_axis(ax)
    power_axis(ax)
    ax.set(title='B   PhyKAN depth with two filters per edge', ylim=(15, 103))
    ax.legend(loc='lower right')

    save(fig, 'pv_penalty_architecture.png')


def locate_candidate(candidates, actor_lr, critic_lr):
    return next(c for c in candidates
                if np.isclose(c['actor_lr'], actor_lr, rtol=1e-9, atol=0)
                and np.isclose(c['critic_lr'], critic_lr, rtol=1e-9, atol=0))


def tuning_records():
    rows = []
    for architecture, (depth, filters, width, actor_lr, critic_lr) in MODELS.items():
        directory = (TUNING / 'MLPs' / '2L' / 'Learning_Rate_Followups' if filters is None
                     else TUNING / 'KANs' / 'Learning_Rate_Followups' / architecture)
        initial = read_json(directory / 'tuning_summary.json')
        adaptive = read_json(directory / 'adaptive' / 'summary.json')
        label = f'PhyKAN · {depth} layer{"s" if depth > 1 else ""}, {filters} filters' if filters else 'MLP · 2 layers'
        rows.append((label, actor_parameters(depth, filters, width), PHYKAN if filters else MLP,
                     locate_candidate(initial['candidates'], actor_lr, critic_lr),
                     initial['selected'], adaptive))
    directory = TUNING / 'MLPs' / '1L' / 'Learning_Rate'
    initial = read_json(directory / 'Tuning' / 'tuning_summary.json')
    for width in (10, 100, 1000):
        adaptive = read_json(directory / 'Adaptive' / f'width_{width}' / 'summary.json')
        rows.append(('MLP · 1 layer', actor_parameters(1, None, width), MLP,
                     locate_candidate(initial['candidates'][str(width)], 1e-4, 1e-3),
                     initial['selected'][str(width)], adaptive))
    return sorted(rows, key=lambda row: (row[2], row[1]))


def plot_rates():
    rows = tuning_records()
    fig, ax = plt.subplots(figsize=(11, 5), layout='constrained')
    for y, (_, count, colour, baseline, grid, adaptive) in enumerate(rows):
        chosen = adaptive['selected']
        start, first, final = (100 * item['mean_score'] for item in (baseline, grid, chosen))
        ax.plot((start, final), (y, y), color=colour, alpha=0.46, lw=2)
        ax.scatter(start, y, marker='s', facecolors='white', edgecolors=colour, zorder=3)
        ax.scatter(first, y, marker='D', s=78, facecolors='white', edgecolors=colour, zorder=3)
        ax.scatter(final, y, s=24, color=colour, zorder=4)
        ax.scatter(100 * np.array(chosen['scores']), [y + 0.22] * len(chosen['scores']),
                   s=15, color=colour, alpha=0.64)
        ax.text(101, y, f"{len(adaptive['candidates'])} pairs", va='center', fontsize=9)
    ax.set(yticks=range(len(rows)), yticklabels=[f'{label}  ·  {n:,} params' for label, n, *_ in rows],
           xlim=(56, 106), xlabel='Power relative to curve peak',
           title='Learning-rate selection at each actor parameter count')
    ax.xaxis.set_major_formatter(PercentFormatter())
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.23)
    ax.set_axisbelow(True)
    entries = [('s', 'Baseline rates', 'white'), ('D', 'Best initial grid pair', 'white'),
               ('o', 'Best after search', INK), ('.', 'Selected pair, individual seeds', INK)]
    ax.legend(handles=[Line2D([], [], marker=mark, color=INK, markerfacecolor=fill,
                              linestyle='none', label=label) for mark, label, fill in entries],
              loc='upper left', bbox_to_anchor=(0, -0.14), ncol=2)
    save(fig, 'pv_learning_rates.png')


def plot_phykan_seed_spread():
    historical = {
        '1L_2filt': SWEEP / '1L_2filt' / 'scores.npy',
        '1L_6filt': ROOT / 'PV_KAN_scores.npy',
        '2L_2filt': SWEEP / '2L_2filt' / 'scores.npy',
    }
    root = TUNING / 'KANs' / 'Learning_Rate_Followups'
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.0), sharey=True, layout='constrained')
    seed_colours = ('#25759b', '#a75420', '#76509c')
    for ax, architecture in zip(axes.flat, ('1L_2filt', '1L_6filt', '2L_2filt', '2L_6filt'), strict=True):
        depth, filters, width, actor_lr, critic_lr = MODELS[architecture]
        count = actor_parameters(depth, filters, width)
        grid = read_json(root / architecture / 'tuning_summary.json')
        baseline = locate_candidate(grid['candidates'], actor_lr, critic_lr)
        winner = read_json(root / architecture / 'adaptive' / 'summary.json')['selected']
        if architecture in historical:
            original_scores = scores(historical[architecture])[-1]
            jitter = np.linspace(-0.14, 0.14, original_scores.size)
            ax.scatter(jitter, original_scores, color=CLIPPED, alpha=0.82, s=24, zorder=3)
        else:
            ax.text(0, 45, 'No saved\nscore series', color=CLIPPED, ha='center')
        for seed, (initial, selected, colour) in enumerate(
                zip(baseline['scores'], winner['scores'], seed_colours, strict=True)):
            ax.plot([1, 2], 100 * np.array([initial, selected]), 'o-', color=colour,
                    label=f'Seed {seed}', zorder=3)
        ax.set(title=f'{depth}L, {filters} filters per edge · {count:,} actor parameters',
               xticks=(0, 1, 2), xticklabels=('Historical runs', 'Baseline rates', 'Selected rates'),
               xlim=(-0.29, 2.29), ylim=(20, 103))
        power_axis(ax)
    axes[0, 0].legend(loc='lower left', ncol=3, fontsize=9)
    save(fig, 'pv_phykan_seed_spread.png')


def plot_original_setting_scaling(directory):
    rows = [read_json(path) for path in sorted(directory.glob('width_*_seed_*.json'))]
    if len(rows) != 9:
        raise ValueError(f'Expected nine scaling pilot trial records, found {len(rows)}')
    fig, ax = plt.subplots(figsize=(7.6, 4.2), layout='constrained')
    counts = sorted({row['actor_parameters'] for row in rows})
    seeds = sorted({row['training_seed'] for row in rows})
    for seed, colour in zip(seeds, ('#25759b', '#a75420', '#76509c'), strict=True):
        trials = sorted((row for row in rows if row['training_seed'] == seed),
                        key=lambda row: row['actor_parameters'])
        power = 100 * np.array([row.get('normalised_power', np.nan) for row in trials])
        ax.plot(counts, power, 'o-', color=colour, label=f'Seed {seed}')
        for count, value in zip(counts, power, strict=True):
            if not np.isfinite(value):
                ax.annotate(f'Seed {seed} failed', (count, 0), xytext=(0, 6),
                            textcoords='offset points', ha='center', color=colour)
    ax.set(title=f'Original PhyKAN settings · {rows[0]["training_episodes"]} training episodes',
           xlabel='Trainable actor parameters', xticks=counts,
           xticklabels=[f'{n:,}' for n in counts], ylim=(0, 103))
    power_axis(ax)
    ax.legend(loc='lower right', ncol=3, fontsize=9)
    save(fig, 'pv_original_setting_scaling.png')


def plot_clipping(directory, filename):
    rows = [read_json(path) for path in sorted(directory.glob('*.json'))]
    if len(rows) != 12:
        raise ValueError(f'Expected 12 trial records in {directory}, found {len(rows)}')
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.2), layout='constrained')
    seed_colours = ('#25759b', '#a75420', '#76509c')

    for column, name in enumerate(('PhyKAN', 'MLP')):
        model = [row for row in rows if row['model'] == name]
        seeds = sorted({row['training_seed'] for row in model})
        top, bottom = axes[:, column]
        for seed_index, (seed, colour) in enumerate(zip(seeds, seed_colours, strict=True)):
            paired = {row['clip_training_voltage']: row for row in model if row['training_seed'] == seed}
            before = paired[True]['initial_evaluation']
            after = [paired[clip].get('final_evaluation', {}) for clip in (True, False)]
            powers = [100 * entry.get('normalised_power', np.nan) for entry in [before, *after]]
            excursions = [100 * entry.get('out_of_range_step_fraction', np.nan) for entry in after]
            top.plot(range(3), powers, 'o-', color=colour, label=f'Seed {seed}')
            bottom.plot(np.arange(2) + (seed_index - 1) * 0.025, excursions, 'o-', color=colour)
            for x, power in enumerate(powers[1:], start=1):
                if not np.isfinite(power):
                    top.text(x, 5 + 5 * seeds.index(seed), 'Failed', color=colour, ha='center')
        top.set(title=f'{name} · {model[0]["actor_parameters"]:,} actor parameters',
                xticks=(0, 1, 2), xticklabels=('Before training', 'Clipped training', 'Unclipped training'),
                ylim=(0, 103), xlim=(-0.15, 2.15))
        power_axis(top)
        if column == 0:
            top.legend(loc='lower left', ncol=3, fontsize=9, handlelength=1)
        voltage_labels = []
        for clip, label in ((True, 'Clipped training'), (False, 'Unclipped training')):
            evaluations = [row['final_evaluation'] for row in model
                           if row['clip_training_voltage'] == clip and 'final_evaluation' in row]
            if evaluations:
                vmin = min(result['min_voltage'] for result in evaluations)
                vmax = max(result['max_voltage'] for result in evaluations)
                label += f'\n{vmin:,.1f} to {vmax:,.1f} V'
            voltage_labels.append(label)
        bottom.set(xticks=(0, 1), xticklabels=voltage_labels,
                   ylabel='Steps outside 0–200 V', ylim=(-4, 103), xlim=(-0.15, 1.15))
        bottom.yaxis.set_major_formatter(PercentFormatter())
        bottom.grid(axis='y', alpha=0.22)
        bottom.set_axisbelow(True)
    fig.suptitle(f'{rows[0]["training_episodes"]} training episodes · evaluation voltage always unclipped',
                 fontsize=13, fontweight='bold')
    save(fig, filename)


def main():
    setup_plotting()
    plot_historical_comparisons()
    plot_rates()
    plot_phykan_seed_spread()
    plot_clipping(HPC / 'Control' / 'Clipping_Pilot', 'pv_clipping_pilot.png')
    followup = HPC / 'Control' / 'Clipping_Followup'
    if len(list(followup.glob('*.json'))) == 12:
        plot_clipping(followup, 'pv_clipping_followup.png')
    scaling = HPC / 'Control' / 'Original_Setting_Scaling_Pilot'
    if len(list(scaling.glob('width_*_seed_*.json'))) == 9:
        plot_original_setting_scaling(scaling)


if __name__ == '__main__':
    main()
