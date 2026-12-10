"""Compare PhyKAN PPO evaluation robustness against actor parameter count."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SWEEP_DIR = (
    REPOSITORY_ROOT
    / 'Review_Responses'
    / 'CartPole'
    / 'PhyKAN_2filt'
    / 'PPO_Results'
    / 'Sweep'
)
ISOLATION_DIR = (
    REPOSITORY_ROOT
    / 'Review_Responses'
    / 'CartPole'
    / 'PhyKAN_2filt'
    / 'PPO_Results'
    / 'Isolation'
)
MLP_SWEEP_DIR = (
    REPOSITORY_ROOT
    / 'Review_Responses'
    / 'CartPole'
    / 'PhyKAN_2filt'
    / 'PPO_Results'
    / 'MLP_Sweep'
)
DEFAULT_OUTPUT = Path(__file__).resolve().parent / 'figures'


def actor_parameter_count(width):
    shape = [4, width, width, width, 1]
    edge_count = sum(left * right for left, right in zip(shape[:-1], shape[1:]))
    return 6 * edge_count


def evaluation_row(path, series, width, seed, parameter_count):
    evaluation = np.load(path, allow_pickle=False)
    if evaluation.shape != (20,):
        raise ValueError(f'Unexpected evaluation shape {evaluation.shape}: {path}')
    if np.any((evaluation < 1) | (evaluation > 500)):
        raise ValueError(f'Invalid evaluation lengths: {path}')
    return {
        'series': series,
        'width': width,
        'seed': seed,
        'parameter_count': parameter_count,
        'evaluation_episode_count': len(evaluation),
        'mean_upright_duration': float(evaluation.mean()),
        'upright_duration_sd': float(evaluation.std()),
        'capped_episode_count': int((evaluation == 500).sum()),
        'capped_episode_fraction': float((evaluation == 500).mean()),
    }


def collect_data():
    rows = []
    for marker in sorted(SWEEP_DIR.glob('N=*, Seed=*/completed.json')):
        metadata = json.loads(marker.read_text())
        if metadata['steps'] != 100_000:
            raise ValueError(f'Unexpected PPO training budget in {marker}')
        folder = marker.parent
        evaluation_path = folder / next(
            name for name in metadata['files'] if 'Evaluation Trial Lengths' in name
        )
        rows.append(evaluation_row(
            evaluation_path,
            'PhyKAN actor / PhyKAN critic',
            int(metadata['width']),
            int(metadata['seed']),
            actor_parameter_count(int(metadata['width'])),
        ))
    if len(rows) < 100:
        raise ValueError('Expected at least 100 completed PhyKAN PPO sweep runs')

    mlp_markers = sorted(MLP_SWEEP_DIR.glob('Parameters=*, Width=*, Seed=*/completed.json'))
    if len(mlp_markers) >= 100:
        for marker in mlp_markers:
            metadata = json.loads(marker.read_text())
            if metadata['steps'] != 100_000:
                raise ValueError(f'Unexpected MLP PPO training budget in {marker}')
            evaluation_path = marker.parent / next(
                name for name in metadata['files']
                if 'Evaluation Trial Lengths' in name
            )
            rows.append(evaluation_row(
                evaluation_path,
                'MLP actor / MLP critic',
                int(metadata['width']),
                int(metadata['seed']),
                int(metadata['parameters']),
            ))
    else:
        mlp_conditions = {
            'mlp-kan': ('MLP actor / PhyKAN critic', 0),
            'mlp-kan-seed1': ('MLP actor / PhyKAN critic', 1),
            'mlp-mlp': ('MLP actor / MLP critic', 0),
        }
        for folder_name, (series, seed) in mlp_conditions.items():
            evaluation_path, = (ISOLATION_DIR / folder_name).glob(
                'PPO Evaluation*.npy'
            )
            rows.append(evaluation_row(
                evaluation_path,
                series,
                10,
                seed,
                1471,
            ))
    return pd.DataFrame(rows)


def summarise_runs(data):
    return (
        data.groupby(['series', 'width', 'parameter_count'], as_index=False)
        .agg(
            seed_count=('seed', 'count'),
            mean_upright_duration=('mean_upright_duration', 'mean'),
            mean_upright_duration_sd=('mean_upright_duration', 'std'),
            mean_capped_episode_fraction=('capped_episode_fraction', 'mean'),
            capped_episode_fraction_sd=('capped_episode_fraction', 'std'),
        )
    )


def plot_comparison(data, summary, output_dir):
    styles = {
        'PhyKAN actor / PhyKAN critic': ('#007A3D', 'D', 'PhyKAN (PPO)'),
        'MLP actor / PhyKAN critic': (
            '#1F77B4', 's', 'MLP actor + PhyKAN critic'
        ),
        'MLP actor / MLP critic': ('#1F77B4', 'o', 'MLP (Tanh, PPO)'),
    }
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(7.2, 6.2),
        sharex=True,
        gridspec_kw={'height_ratios': [1.0, 0.72]},
    )
    rng = np.random.default_rng(20251209)
    for series, (colour, marker, legend_label) in styles.items():
        rows = data[data['series'] == series].sort_values(['parameter_count', 'seed'])
        if rows.empty:
            continue
        series_summary = summary[summary['series'] == series].sort_values(
            'parameter_count'
        )
        jitter = np.exp(rng.uniform(-0.025, 0.025, size=len(rows)))
        axes[0].scatter(
            rows['parameter_count'] * jitter,
            rows['mean_upright_duration'],
            s=15,
            color=colour,
            alpha=0.42,
            edgecolors='none',
            zorder=2,
        )
        axes[0].errorbar(
            series_summary['parameter_count'],
            series_summary['mean_upright_duration'],
            yerr=series_summary['mean_upright_duration_sd'].fillna(0.0),
            color=colour,
            marker=marker,
            markersize=4.8,
            linewidth=1.6,
            capsize=3,
            label=legend_label,
            zorder=3,
        )
        axes[1].plot(
            series_summary['parameter_count'],
            series_summary['mean_capped_episode_fraction'],
            color=colour,
            marker=marker,
            markersize=4.8,
            linewidth=1.6,
            zorder=3,
        )
    axes[0].set_ylim(0, 515)
    axes[0].set_ylabel('Mean evaluation upright\nduration (transitions)')
    axes[0].legend(frameon=False, loc='lower center')

    cap_axis = axes[1]
    cap_axis.set_ylim(-0.05, 1.05)
    cap_axis.set_ylabel('Fraction reaching\n500 transitions')
    cap_axis.set_xlabel('Trainable actor parameters')
    cap_axis.set_xscale('log')

    for axis in axes:
        axis.set_xlim(0.9 * data['parameter_count'].min(), 13_000)
        axis.grid(True, which='major', axis='both', alpha=0.18, linewidth=0.6)
        axis.grid(True, which='minor', axis='x', alpha=0.08, linewidth=0.4)
        axis.spines[['top', 'right']].set_visible(False)

    figure.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ('png', 'pdf'):
        figure.savefig(
            output_dir / f'ppo_cartpole_parameter_scaling.{extension}',
            dpi=600,
            bbox_inches='tight',
        )
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    data = collect_data()
    summary = summarise_runs(data)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output_dir / 'ppo_cartpole_seed_results.csv', index=False)
    summary.to_csv(args.output_dir / 'ppo_cartpole_parameter_scaling.csv', index=False)
    plot_comparison(data, summary, args.output_dir)


if __name__ == '__main__':
    main()
