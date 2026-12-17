"""Plot the expanded PPO learning-rate grids for the selected PhyKAN architectures."""

import argparse
import csv
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


DIRECTORY = Path(__file__).resolve().parent
RESULTS = DIRECTORY / 'PhyKAN_2filt' / 'PPO_Results' / 'OutputGains'
GRIDS = (
    ('1 layer, width 4', RESULTS / 'Learning_Rate_Extended' / 'grid_summary.csv'),
    ('2 layers, width 4', RESULTS / 'Learning_Rate_Deeper_W4_W3' / '2L' / 'grid_summary.csv'),
    ('3 layers, width 3', RESULTS / 'Learning_Rate_Deeper_W4_W3' / '3L' / 'grid_summary.csv'),
)
BROAD_GRIDS = tuple(
    (label, RESULTS / 'Learning_Rate_Broad' / f'{depth}L' / 'grid_summary.csv')
    for depth, (label, _) in enumerate(GRIDS, start=1)
)
SEEDS = 10


def read_grid(path):
    with path.open(newline='') as file:
        rows = list(csv.DictReader(file))
    solves = {}
    mean_steps = {}
    for row in rows:
        pair = float(row['actor_lr']), float(row['critic_lr'])
        count = int(row['fully_capped_seeds'])
        evaluated = int(row['evaluated_seeds'])
        failures = int(row['numerical_failures'])
        if pair in solves or evaluated + failures != SEEDS or not 0 <= count <= evaluated <= SEEDS:
            raise ValueError(f'Invalid or duplicate rate pair {pair} in {path}')
        solves[pair] = count
        mean_steps[pair] = float(row['mean_evaluation_steps'] or '-inf')

    actor_rates = sorted({actor for actor, _ in solves})
    critic_rates = sorted({critic for _, critic in solves})
    if set(solves) != set(product(actor_rates, critic_rates)) or not solves:
        raise ValueError(f'Expected a complete actor–critic grid in {path}')
    scores = {pair: (solves[pair], mean_steps[pair]) for pair in solves}
    best_score = max(scores.values())
    selected = [pair for pair, score in scores.items() if score == best_score]
    # Image rows are critic rates, with the lowest rate at the bottom.
    data = np.array([[solves[actor, critic] for actor in actor_rates] for critic in critic_rates])
    return actor_rates, critic_rates, data, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DIRECTORY / 'figures')
    parser.add_argument('--broad', action='store_true', help='Plot the completed seven-rate grids')
    args = parser.parse_args()

    grids = BROAD_GRIDS if args.broad else GRIDS
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.7) if args.broad else (11, 4), layout='constrained')
    figure.suptitle('PhyKAN PPO learning-rate sweeps', fontsize=15, fontweight='bold')
    for index, (axis, (title, path)) in enumerate(zip(axes, grids, strict=True)):
        actor_rates, critic_rates, data, selected_rates = read_grid(path)
        artist = axis.imshow(data, origin='lower', cmap='viridis', vmin=0, vmax=SEEDS)
        axis.set_title(title, fontsize=12, pad=10)
        axis.set_xlabel('Actor learning rate')
        axis.set_xticks(range(len(actor_rates)), [f'{rate:g}' for rate in actor_rates])
        axis.set_yticks(range(len(critic_rates)), [f'{rate:g}' for rate in critic_rates])
        if index == 0:
            axis.set_ylabel('Critic learning rate')

        for (row, column), count in np.ndenumerate(data):
            red, green, blue, _ = artist.cmap(artist.norm(count))
            brightness = 0.2126 * red + 0.7152 * green + 0.0722 * blue
            axis.text(column, row, str(count), ha='center', va='center',
                      color='black' if brightness > 0.53 else 'white', fontsize=10)

        for actor_lr, critic_lr in selected_rates:
            column = actor_rates.index(actor_lr)
            row = critic_rates.index(critic_lr)
            selected = (column - 0.46, row - 0.46)
            axis.add_patch(Rectangle(selected, 0.92, 0.92, fill=False, edgecolor='white', linewidth=3))
            axis.add_patch(Rectangle(selected, 0.92, 0.92, fill=False, edgecolor='#a5224f', linewidth=1.4))

    colourbar = figure.colorbar(artist, ax=axes, shrink=0.85, pad=0.025, ticks=range(0, SEEDS + 1, 2))
    colourbar.set_label('Seeds solved (out of 10)')
    figure.supxlabel(
        'Outlines mark the best grid scores. A solve requires 500 steps in all 20 deterministic evaluations.',
        fontsize=9,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = 'ppo_cartpole_learning_rate_heatmaps'
    if args.broad:
        stem += '_broad'
    figure.savefig(args.output_dir / f'{stem}.png', dpi=240)
    figure.savefig(args.output_dir / f'{stem}.pdf')
    plt.close(figure)


if __name__ == '__main__':
    main()
