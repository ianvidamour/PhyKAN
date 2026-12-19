"""Plot policy, critic and intervention measurements from the seed study."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
BLUE = '#097485'
ORANGE = '#bd481e'
GREY = '#6e7478'
SEED_COLOURS = {0: BLUE, 1: ORANGE, 3: '#5d6dba', 4: '#49845d', 5: '#976949'}

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.titleweight': 'bold',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'axes.axisbelow': True,
    'grid.alpha': .19,
    'legend.frameon': False,
    'figure.facecolor': 'white',
    'savefig.facecolor': 'white',
})


def finish(figure, title, subtitle, folder, name):
    subtitle_y = .98 - 33 / (72 * figure.get_figheight())
    figure.suptitle(title, x=.08, ha='left', y=.98, fontsize=20, weight='bold')
    figure.text(.08, subtitle_y, subtitle, color='#475056', ha='left', fontsize=10)
    figure.tight_layout(rect=(.025, .04, .975, subtitle_y - .035), h_pad=2.0, w_pad=2.0)
    figure.savefig(folder / f'{name}.png', dpi=180)
    figure.savefig(folder / f'{name}.pdf')
    plt.close(figure)


def episodes_axis(axis, title, ylabel):
    axis.set(ylabel=ylabel, xlabel='Training episode')
    axis.set_title(title, loc='left')


def percent(axis, limits=None):
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    if limits:
        axis.set_ylim(limits)


def learning_dynamics(probes, runs, folder):
    figure, axes = plt.subplots(2, 3, figsize=(14, 8))
    titles = (
        ('Power on common scenarios', 'Fraction of curve peak'),
        ('First move below and above peak', 'Mean voltage change (V)'),
        ('Training proposals at voltage bounds', 'Fraction of steps'),
        ('Critic value calibration', 'Error in discounted reward'),
        ('Weak critic action gradient', 'Fraction with |∂Q/∂a| < 10⁻⁴'),
        ('Critic preference when +2 V pays off', 'Fraction choosing +2 V'),
    )
    baseline = probes.query("condition == 'baseline' and seed in [0, 1]")
    for seed, data in baseline.groupby('seed'):
        colour = SEED_COLOURS[seed]
        label = f'Seed {seed}'
        x = data.episode
        axes[0, 0].plot(x, data.power_fraction, color=colour, lw=2, label=label)
        axes[0, 1].plot(x, data.first_action_below_peak, color=colour, lw=2,
                        label=f'{label}, below')
        axes[0, 1].plot(x, data.first_action_above_peak, color=colour, lw=1.5,
                        ls='--', label=f'{label}, above')
        trace = pd.read_csv(runs / 'baseline' / f'seed_{seed}' / 'training.csv')
        trace = trace[trace.episode <= x.max()]
        axes[0, 2].plot(trace.episode, trace.boundary_fraction.rolling(40, min_periods=10).mean(),
                        color=colour, lw=1.65)
        axes[1, 0].plot(x, data.q_rmse, color=colour, lw=2, label=f'{label}, RMSE')
        axes[1, 0].plot(x, data.q_bias, color=colour, ls='--', lw=1.4, label=f'{label}, bias')
        axes[1, 1].plot(x, data.weak_dq_da_fraction, color=colour, lw=2)
        axes[1, 2].plot(x, data.below_peak_positive_preferred_when_better, color=colour, lw=2)

    axes[0, 1].axhline(0, color=GREY, lw=.8)
    axes[1, 0].axhline(0, color=GREY, lw=.8)
    axes[1, 2].axhline(.5, color=GREY, ls=':', lw=1)
    for axis, (title, ylabel) in zip(axes.flat, titles):
        episodes_axis(axis, title, ylabel)
    for axis, limits in ((axes[0, 0], (.25, 1)), (axes[0, 2], None),
                         (axes[1, 1], (0, 1.02)), (axes[1, 2], (0, 1.02))):
        percent(axis, limits)
    for axis in (axes[0, 0], axes[0, 1], axes[1, 0]):
        axis.legend(fontsize=8, loc='best')
    finish(figure, 'Same architecture, diverging policies',
           '1,800 trainable actor parameters · baseline rates · shared 256-scenario checkpoint evaluation',
           folder, 'learning_dynamics')


def compare_at_episode(probes, axis, episode, condition, seeds):
    points = probes[probes.episode.eq(episode)].pivot(index='seed', columns='condition',
                                                     values='power_fraction')
    pairs = points.reindex(index=seeds, columns=['baseline', condition]).dropna()
    for seed, row in pairs.iterrows():
        axis.plot([0, 1], row.to_numpy(), color=SEED_COLOURS[seed], lw=1.55,
                  marker='o', ms=5, label=f'Seed {seed}')
    if len(pairs):
        axis.plot([0, 1], pairs.mean().to_numpy(), color='#22282d', ls='--', marker='D',
                  ms=4, lw=1.4, label='Paired mean')
    return len(pairs)


def mitigations(probes, folder):
    figure = plt.figure(figsize=(13, 8))
    grid = figure.add_gridspec(2, 6)
    learning_axis = figure.add_subplot(grid[0, :3])
    early_axis = figure.add_subplot(grid[0, 3:])
    endpoint_axes = [figure.add_subplot(grid[1, start:start+2]) for start in (0, 2, 4)]
    mapping = [('baseline', 'Baseline', '-'), ('lower_critic_lr', 'Lower critic LR', '--'),
               ('scaled_critic_action', 'Critic action ÷ 10', ':'),
               ('symmetric_exploration', 'Exploration', '-.')]
    for condition, label, linestyle in mapping:
        for seed in (0, 1):
            data = probes[(probes.condition == condition) & (probes.seed == seed)]
            if data.empty:
                continue
            colour = SEED_COLOURS[seed]
            if condition in ('baseline', 'lower_critic_lr'):
                learning_axis.plot(data.episode, data.power_fraction, color=colour, ls=linestyle,
                                   lw=1.7, label=f'{label} · seed {seed}')
            early = data[data.episode <= 600]
            early_axis.plot(early.episode, early.power_fraction, color=colour, ls=linestyle,
                            lw=1.7, label=f'{label} · seed {seed}')
    episodes_axis(learning_axis, 'Baseline and lower critic learning rate', 'Fraction of curve peak')
    episodes_axis(early_axis, 'First 600 episodes', 'Fraction of curve peak')
    learning_axis.legend(fontsize=8, ncol=2, loc='best')
    early_axis.legend(fontsize=7.5, ncol=2, loc='best')
    early_axis.set_xlim(0, 610)
    for axis, episode, condition, label, seeds in (
        (endpoint_axes[0], 2000, 'lower_critic_lr', 'Lower critic LR', (3, 4, 5)),
        (endpoint_axes[1], 600, 'scaled_critic_action', 'Critic action ÷ 10', (0, 1, 3)),
        (endpoint_axes[2], 600, 'symmetric_exploration', 'Exploration', (0, 1, 3)),
    ):
        n = compare_at_episode(probes, axis, episode, condition, seeds)
        axis.set_xticks([0, 1], ['Baseline', label])
        axis.set_xlim(-.16, 1.16)
        axis.set_ylabel('Fraction of curve peak')
        axis.set_title(f'Episode {episode:,} · paired seeds (n={n})', loc='left')
        if n:
            axis.legend(fontsize=8, loc='best')
    percent(learning_axis, (.25, 1))
    percent(early_axis, (0, 1))
    for axis in endpoint_axes:
        percent(axis, (0, 1))
    finish(figure, 'Which changes improve the policy?',
           'Identical reward and actor size · endpoint lines join paired seeds',
           folder, 'mitigations')


def initialisation(probes, folder):
    conditions = [
        ('baseline', False, False),
        ('swapped_actor_init', True, False),
        ('swapped_critic_init', False, True),
        ('swapped_both_init', True, True),
    ]
    figure, axes = plt.subplots(1, 2, figsize=(9, 5.6))
    for seed, axis in enumerate(axes):
        values = np.full((2, 2), np.nan)
        for condition, actor_swapped, critic_swapped in conditions:
            row = probes[(probes.condition == condition) &
                         (probes.seed == seed) & (probes.episode == 300)]
            if len(row):
                values[seed ^ actor_swapped, seed ^ critic_swapped] = row['power_fraction'].iloc[0]
        axis.imshow(values, cmap='YlGnBu', vmin=.35, vmax=1)
        axis.set_xticks([0, 1], ['0', '1'])
        axis.set_yticks([0, 1], ['0', '1'])
        axis.set(xlabel='Critic initialisation seed', ylabel='Actor initialisation seed')
        axis.set_title(f'Training draw seed {seed}', loc='left')
        axis.grid(False)
        for i, j in np.ndindex(values.shape):
            if np.isfinite(values[i, j]):
                axis.text(j, i, f'{values[i, j]:.1%}', ha='center', va='center',
                          fontsize=16, weight='bold',
                          color='white' if values[i, j] > .74 else '#1a262c')
    finish(figure, 'Crossing initialisation and training draws',
           'Episode 300 · common evaluation draws · one trained actor per cell',
           folder, 'initialisation')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=HERE / 'runs')
    parser.add_argument('--probes', type=Path, default=HERE / 'checkpoint_probes.csv')
    parser.add_argument('--output', type=Path, default=HERE)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.probes).sort_values('episode')
    learning_dynamics(data, args.runs, args.output)
    mitigations(data, args.output)
    initialisation(data, args.output)
