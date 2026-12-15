"""Verify completed sweep checkpoints and compare deterministic evaluations."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from KAN_CartPole_continuous_PPO import NORMALISATION_METHOD


def read_run(root, depth, width, seed, method):
    suffix = f'N={width}, Seed={seed}'
    folder = root / suffix
    metadata = json.loads((folder / 'completed.json').read_text())
    checkpoint = torch.load(folder / f'PPO Networks, {suffix}.pt', map_location='cpu', weights_only=True)
    shape = [4] + [width] * depth + [1]
    if (
        metadata['steps'] != 100_000
        or (metadata.get('hidden_layers', 3), metadata['width'], metadata['seed']) != (depth, width, seed)
        or checkpoint['steps'] != 100_000
        or checkpoint['shape'] != shape
        or checkpoint['critic_shape'] != shape
        or checkpoint['filters_per_unit'] != 2
        or checkpoint.get('activation_normalisation') != method
    ):
        raise ValueError(f'Unexpected experiment configuration in {folder}')
    expected_shapes = [(n_in, n_out, 2, 3) for n_in, n_out in zip(shape[:-1], shape[1:])]
    for network in ('actor', 'critic'):
        filters = checkpoint[f'{network}_filters']
        if [tuple(layer.shape) for layer in filters] != expected_shapes or any(
            not torch.isfinite(layer).all() for layer in filters
        ):
            raise ValueError(f'Invalid {network} filters in {folder}')
        if method is not None:
            stats = checkpoint[f'{network}_hidden_statistics']
            if len(stats) != depth or any(
                mean.shape != (width,) or spread.shape != (width,)
                or not torch.isfinite(mean).all() or not torch.isfinite(spread).all()
                or not (spread >= 0).all()
                for mean, spread in stats
            ):
                raise ValueError(f'Invalid {network} activation statistics in {folder}')
    if method == NORMALISATION_METHOD and any(
        checkpoint[key].shape != (100_000, 4) or not torch.isfinite(checkpoint[key]).all()
        for key in ('calibration_states', 'critic_calibration_states')
    ):
        raise ValueError(f'Invalid full training observation history in {folder}')
    evaluation = np.load(folder / f'PPO Evaluation Trial Lengths, {suffix}.npy', allow_pickle=False)
    capped = int(np.count_nonzero(evaluation == 500))
    if (
        evaluation.shape != (20,) or not np.all((evaluation >= 1) & (evaluation <= 500))
        or metadata['capped'] != capped or not np.isclose(metadata['mean_evaluation'], evaluation.mean())
    ):
        raise ValueError(f'Invalid evaluation in {folder}')
    return float(evaluation.mean()), capped


def main():
    torch.set_num_threads(1)
    experiment = Path(__file__).resolve().parent
    comparison = (
        ('raw', experiment.parent / 'PhyKAN_2filt' / 'PPO_Results', None),
        ('frozen', experiment.parent / 'PPO_Activation_Normalisation' / 'PPO_Results', 'fixed_hidden_batch_statistics'),
        ('minibatch', experiment / 'PPO_Results', NORMALISATION_METHOD),
    )
    rows = []
    for condition, results, method in comparison:
        for depth in (1, 2, 3):
            sweep = results / ('Sweep' if depth == 3 else f'Sweep_{depth}L')
            for width in (2, 3, 4):
                for seed in range(10):
                    mean, capped = read_run(sweep, depth, width, seed, method)
                    rows.append((condition, depth, width, seed, mean, capped))

    with (experiment / 'seed_summary.csv').open('w', newline='') as output:
        writer = csv.writer(output)
        writer.writerow(('condition', 'hidden_layers', 'width', 'seed', 'mean_steps', 'episodes_at_cap'))
        writer.writerows(rows)
    for condition, _, _ in comparison:
        for depth in (1, 2, 3):
            for width in (2, 3, 4):
                group = [row[4:] for row in rows if row[:3] == (condition, depth, width)]
                means, caps = np.array(group).T
                print(
                    f'{condition:10s} depth {depth} width {width}: mean {means.mean():.2f}, '
                    f'cap {int(caps.sum())}/200, all 20 on {np.count_nonzero(caps == 20)}/10 seeds'
                )


if __name__ == '__main__':
    main()
