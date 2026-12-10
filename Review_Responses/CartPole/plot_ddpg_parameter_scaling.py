"""Compare DDPG CartPole peak upright duration against actor parameter count."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


EMA_ALPHA = 0.1
EPISODE_COUNT = 1000
KAN_6_WIDTHS = [5, 6, 7, 8, 9, 10, 15, 20, 25, 30]
KAN_2_WIDTHS = [5, 6, 7, 8, 9, 10, 15, 20, 25, 30]
MLP_WIDTHS = [20, 30, 40, 50, 75, 100, 125, 150, 200, 250]
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OLD_DATA = Path.home() / 'PhyKAN_ian' / 'raw_data' / 'Continuous_Cartpole'
DEFAULT_OUTPUT = Path(__file__).resolve().parent / 'figures'


def exponential_average(signal):
    filtered = np.zeros_like(signal, dtype=np.float64)
    for index in range(1, len(signal)):
        filtered[index] = (
            (1.0 - EMA_ALPHA) * filtered[index - 1]
            + EMA_ALPHA * signal[index]
        )
    return filtered


def peak_filtered_trial_length(path):
    trial_lengths = np.load(path, allow_pickle=False)
    if trial_lengths.ndim != 1 or not 1 <= len(trial_lengths) <= EPISODE_COUNT:
        raise ValueError(f'Unexpected trial-length shape {trial_lengths.shape}: {path}')
    padded = np.zeros(EPISODE_COUNT, dtype=np.float64)
    padded[:len(trial_lengths)] = trial_lengths
    return np.amax(exponential_average(padded))


def load_series(data_dir, widths, runs, filename, series_name):
    rows = []
    for width in widths:
        peaks = []
        for run in range(runs):
            path = data_dir / filename.format(width=width, run=run)
            if not path.is_file():
                raise FileNotFoundError(f'Missing {series_name} result: {path}')
            peaks.append(peak_filtered_trial_length(path))
        peak_values = np.asarray(peaks)
        rows.append({
            'series': series_name,
            'width': width,
            'runs': runs,
            'parameter_count': None,
            'peak_upright_duration_mean': peak_values.mean(),
            'peak_upright_duration_sd': peak_values.std(),
            'peak_upright_duration_min': peak_values.min(),
            'peak_upright_duration_max': peak_values.max(),
        })
    return rows


def mlp_actor_parameters(width):
    shape = [4, width, width, width, 1]
    edges = sum(left * right for left, right in zip(shape[:-1], shape[1:]))
    biases = sum(shape[1:])
    return edges + biases


def collect_mlp_activation_data():
    review_dir = REPOSITORY_ROOT / 'Review_Responses' / 'CartPole'
    relu_mlp = load_series(
        review_dir / 'ReLU_DDPG' / 'Model_Data',
        MLP_WIDTHS,
        10,
        (
            'MLP Trial Lengths, CartPole Continous, Activation=ReLU, '
            'N={width}, Run={run}.npy'
        ),
        'MLP (ReLU, current run)',
    )
    silu_mlp = load_series(
        review_dir / 'SiLU_DDPG' / 'Model_Data',
        MLP_WIDTHS,
        10,
        'MLP Trial Lengths, CartPole Continous, N={width}, Run={run}.npy',
        'MLP (SiLU)',
    )
    for row in relu_mlp + silu_mlp:
        row['parameter_count'] = mlp_actor_parameters(row['width'])
    return pd.DataFrame(relu_mlp + silu_mlp)


def kan_actor_parameters(width, filters):
    shape = [4, width, width, width, 1]
    edge_count = sum(left * right for left, right in zip(shape[:-1], shape[1:]))
    return filters * 3 * edge_count


def collect_data(old_data_dir):
    review_dir = REPOSITORY_ROOT / 'Review_Responses' / 'CartPole'
    old_hpc_dir = old_data_dir / 'HPC_Data'

    data = []
    old_mlp = load_series(
        old_hpc_dir,
        MLP_WIDTHS,
        20,
        'MLP Trial Lengths, CartPole Continous, N={width}, Run={run}.npy',
        'MLP (ReLU)',
    )
    silu_mlp = load_series(
        review_dir / 'SiLU_DDPG' / 'Model_Data',
        MLP_WIDTHS,
        10,
        'MLP Trial Lengths, CartPole Continous, N={width}, Run={run}.npy',
        'MLP (SiLU)',
    )
    rerun_relu_mlp = load_series(
        review_dir / 'ReLU_DDPG' / 'Model_Data',
        MLP_WIDTHS,
        10,
        (
            'MLP Trial Lengths, CartPole Continous, Activation=ReLU, '
            'N={width}, Run={run}.npy'
        ),
        'MLP (ReLU, Re-run)',
    )
    kan_6 = load_series(
        old_hpc_dir,
        KAN_6_WIDTHS,
        10,
        'Trial Lengths, CartPole Continous, N={width}, Run={run}.npy',
        'PhyKAN (6 filters)',
    )
    kan_2 = load_series(
        review_dir / 'PhyKAN_2filt' / 'DDPG_Results',
        KAN_2_WIDTHS,
        10,
        'Trial Lengths, CartPole 2filt Continous, N={width}, Run={run}.npy',
        'PhyKAN (2 filters)',
    )

    for row in old_mlp + silu_mlp + rerun_relu_mlp:
        row['parameter_count'] = mlp_actor_parameters(row['width'])
    for row in kan_6:
        row['parameter_count'] = kan_actor_parameters(row['width'], 6)
    for row in kan_2:
        row['parameter_count'] = kan_actor_parameters(row['width'], 2)
    data.extend(old_mlp + rerun_relu_mlp + silu_mlp + kan_6 + kan_2)
    return pd.DataFrame(data)


def plot_comparison(summary, output_dir):
    styles = {
        'MLP (ReLU)': ('#4D4D4D', 'o', '--'),
        'MLP (ReLU, Re-run)': ('#D95F02', 'o', '-'),
        'MLP (SiLU)': ('#1F77B4', 's', '-'),
        'PhyKAN (6 filters)': ('#9467BD', '^', '--'),
        'PhyKAN (2 filters)': ('#007A3D', 'D', '-'),
    }
    figure, axis = plt.subplots(figsize=(7.2, 4.5))
    for series, colour, marker, line_style in (
        (name, *styles[name]) for name in styles
    ):
        rows = summary[summary['series'] == series].sort_values('parameter_count')
        mean = rows['peak_upright_duration_mean'].to_numpy()
        sd = rows['peak_upright_duration_sd'].to_numpy()
        parameters = rows['parameter_count'].to_numpy()
        axis.plot(
            parameters,
            mean,
            label=series,
            color=colour,
            marker=marker,
            markersize=4.5,
            linewidth=1.6,
            linestyle=line_style,
        )
        axis.fill_between(
            parameters,
            np.maximum(0.0, mean - sd),
            np.minimum(500.0, mean + sd),
            color=colour,
            alpha=0.16,
            linewidth=0,
        )

    axis.set_xscale('log')
    axis.set_xlim(100, 2_000_000)
    axis.set_ylim(0, 515)
    axis.set_xlabel('Trainable actor parameters')
    axis.set_ylabel('Peak filtered upright duration (transitions)')
    axis.grid(True, which='major', axis='both', alpha=0.18, linewidth=0.6)
    axis.grid(True, which='minor', axis='x', alpha=0.08, linewidth=0.4)
    axis.legend(frameon=False, ncols=2, loc='lower right')
    axis.spines[['top', 'right']].set_visible(False)
    figure.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ('png', 'pdf'):
        figure.savefig(
            output_dir / f'ddpg_cartpole_parameter_scaling.{extension}',
            dpi=600,
            bbox_inches='tight',
        )
    plt.close(figure)


def plot_mlp_activation_comparison(summary, output_dir):
    styles = {
        'MLP (ReLU, current run)': ('#D95F02', 'o'),
        'MLP (SiLU)': ('#1F77B4', 's'),
    }
    review_dir = REPOSITORY_ROOT / 'Review_Responses' / 'CartPole'
    result_directories = {
        'MLP (ReLU, current run)': review_dir / 'ReLU_DDPG' / 'Model_Data',
        'MLP (SiLU)': review_dir / 'SiLU_DDPG' / 'Model_Data',
    }
    filenames = {
        'MLP (ReLU, current run)': (
            'MLP Trial Lengths, CartPole Continous, Activation=ReLU, '
            'N={width}, Run={run}.npy'
        ),
        'MLP (SiLU)': (
            'MLP Trial Lengths, CartPole Continous, '
            'N={width}, Run={run}.npy'
        ),
    }

    figure, axis = plt.subplots(figsize=(7.2, 4.5))
    for series, colour, marker in (
        (name, *styles[name]) for name in styles
    ):
        rows = summary[summary['series'] == series].sort_values(
            'parameter_count'
        )
        parameters = rows['parameter_count'].to_numpy()
        mean = rows['peak_upright_duration_mean'].to_numpy()
        sd = rows['peak_upright_duration_sd'].to_numpy()
        for _, row in rows.iterrows():
            peaks = [
                peak_filtered_trial_length(
                    result_directories[series]
                    / filenames[series].format(
                        width=int(row['width']),
                        run=run,
                    )
                )
                for run in range(int(row['runs']))
            ]
            axis.scatter(
                np.full(len(peaks), row['parameter_count']),
                peaks,
                color=colour,
                marker=marker,
                alpha=0.22,
                s=18,
                linewidth=0,
                zorder=2,
            )
        axis.plot(
            parameters,
            mean,
            label=series,
            color=colour,
            marker=marker,
            markersize=5,
            linewidth=1.8,
            zorder=3,
        )
        axis.fill_between(
            parameters,
            np.maximum(0.0, mean - sd),
            np.minimum(500.0, mean + sd),
            color=colour,
            alpha=0.16,
            linewidth=0,
            zorder=1,
        )

    axis.set_xscale('log')
    axis.set_xlim(100, 200_000)
    axis.set_ylim(0, 515)
    axis.set_xlabel('Trainable actor parameters')
    axis.set_ylabel('Peak filtered upright duration (transitions)')
    axis.grid(True, which='major', axis='both', alpha=0.18, linewidth=0.6)
    axis.grid(True, which='minor', axis='x', alpha=0.08, linewidth=0.4)
    axis.legend(frameon=False, loc='lower right')
    axis.spines[['top', 'right']].set_visible(False)
    figure.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ('png', 'pdf'):
        figure.savefig(
            output_dir / f'ddpg_cartpole_relu_vs_silu.{extension}',
            dpi=600,
            bbox_inches='tight',
        )
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--old-data-dir', type=Path, default=DEFAULT_OLD_DATA)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        '--mlp-activation-comparison',
        action='store_true',
        help='Plot only the current ReLU and existing SiLU MLP sweeps',
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mlp_activation_comparison:
        summary = collect_mlp_activation_data()
        summary.to_csv(
            args.output_dir / 'ddpg_cartpole_relu_vs_silu.csv',
            index=False,
        )
        plot_mlp_activation_comparison(summary, args.output_dir)
    else:
        summary = collect_data(args.old_data_dir)
        summary.to_csv(
            args.output_dir / 'ddpg_cartpole_parameter_scaling.csv',
            index=False,
        )
        plot_comparison(summary, args.output_dir)


if __name__ == '__main__':
    main()
