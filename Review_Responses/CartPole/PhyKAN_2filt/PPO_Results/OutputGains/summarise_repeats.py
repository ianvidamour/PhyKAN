"""Validate output-gain repeats and compare their held-out evaluations by seed."""

from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
import torch


OUTPUTS = Path(__file__).resolve().parent
RAW_OUTPUTS = OUTPUTS.parent
TRAINING_STEPS = 100_000
EPISODE_LIMIT = 500
EVALUATION_EPISODES = 20


def results(folder, suffix):
    training = np.load(folder / f'PPO Training Trial Lengths, {suffix}.npy', allow_pickle=False)
    evaluation = np.load(folder / f'PPO Evaluation Trial Lengths, {suffix}.npy', allow_pickle=False)
    assert training.ndim == 1 and training.size > 0 and training.sum() <= TRAINING_STEPS, folder
    assert np.all((training >= 1) & (training <= EPISODE_LIMIT)), folder
    assert evaluation.shape == (EVALUATION_EPISODES,), folder
    assert np.all((evaluation >= 1) & (evaluation <= EPISODE_LIMIT)), folder
    return evaluation


def verify_checkpoint(folder, suffix, shape, critic_shape, scale, critic_has_gains):
    saved = torch.load(folder / f'PPO Networks, {suffix}.pt', weights_only=True)
    assert saved['steps'] == TRAINING_STEPS and saved['value_scale'] == scale, folder
    assert saved['shape'] == shape and saved['critic_shape'] == critic_shape, folder
    assert saved['output_gain_implementation'] == 'edge_response_multiplier', folder
    assert ('critic_output_gains' in saved) == critic_has_gains, folder
    for filters in (saved['actor_filters'], saved['critic_filters']):
        assert all(torch.isfinite(layer).all() for layer in filters), folder
    gains = ('actor_output_gains', 'critic_output_gains') if critic_has_gains else ('actor_output_gains',)
    for name in gains:
        tensor = saved[name]
        assert tuple(tensor.shape) == (shape[-2], 1) and torch.isfinite(tensor).all(), folder
        assert torch.any(tensor != 1), folder


def paired_result(raw, enabled):
    return {
        'mean_steps_standard': raw.mean(),
        'mean_steps_output_gains': enabled.mean(),
        'episodes_at_cap_standard': (raw == EPISODE_LIMIT).sum(),
        'episodes_at_cap_output_gains': (enabled == EPISODE_LIMIT).sum(),
    }


def main():
    torch.set_num_threads(1)
    pairs = defaultdict(list)
    for depth in (1, 2, 3):
        name = 'Sweep' if depth == 3 else f'Sweep_{depth}L'
        for width in (2, 3, 4):
            shape = [4] + [width] * depth + [1]
            for seed in range(10):
                suffix = f'N={width}, Seed={seed}'
                enabled_suffix = f'Output Gains, {suffix}'
                folder = OUTPUTS / name / suffix
                verify_checkpoint(folder, enabled_suffix, shape, shape, scale=1, critic_has_gains=True)
                raw = results(RAW_OUTPUTS / name / suffix, suffix)
                enabled = results(folder, enabled_suffix)
                condition = f'{depth}L, width {width}'
                pairs[condition].append({
                    'condition': condition, 'hidden_layers': depth, 'width': width, 'seed': seed,
                    **paired_result(raw, enabled),
                })

    for scale, critic, seeds in ((1, 'PhyKAN', (0, 2, 4, 8)), (16, 'PhyKAN', range(10)),
                                 (1, 'Tanh MLP', range(10))):
        for seed in seeds:
            suffix = f'N=2, Seed={seed}'
            enabled_suffix = f'Output Gains, {suffix}'
            job = f'Scale={scale}' if critic == 'PhyKAN' else 'MLP critic'
            diagnostic_name = Path('Small_PhyKAN_Diagnosis') / f'{job}, Seed={seed}'
            folder = OUTPUTS / diagnostic_name
            critic_shape = [4, 2, 1] if critic == 'PhyKAN' else [4, 10, 1]
            verify_checkpoint(folder, enabled_suffix, [4, 2, 1], critic_shape, scale, critic == 'PhyKAN')
            with (folder / 'rollout_metrics.csv').open() as file:
                measurements = list(csv.DictReader(file))
            assert int(measurements[-1]['steps']) == TRAINING_STEPS, folder
            probes = [row for row in measurements if row['probe_mean_length']]
            assert len(probes) == 5, folder
            raw = results(RAW_OUTPUTS / diagnostic_name, suffix)
            enabled = results(folder, enabled_suffix)
            assert float(probes[-1]['probe_mean_length']) == enabled.mean(), folder
            if critic == 'PhyKAN' and scale == 1:
                reference = results(OUTPUTS / 'Sweep_1L' / suffix, enabled_suffix)
                np.testing.assert_array_equal(reference, enabled, err_msg=str(folder))
            condition = f'1L, width 2, {critic} critic, scale {scale}'
            pairs[condition].append({
                'condition': condition, 'hidden_layers': 1, 'width': 2, 'seed': seed,
                **paired_result(raw, enabled),
            })

    with (OUTPUTS / 'paired_seed_results.csv').open('w', newline='') as file:
        first_row = next(iter(pairs.values()))[0]
        writer = csv.DictWriter(file, fieldnames=first_row.keys())
        writer.writeheader()
        for records in pairs.values():
            writer.writerows(records)

    for condition, records in pairs.items():
        values_before = np.array([row['mean_steps_standard'] for row in records])
        values_after = np.array([row['mean_steps_output_gains'] for row in records])
        caps_before = sum(row['episodes_at_cap_standard'] == EVALUATION_EPISODES for row in records)
        caps_after = sum(row['episodes_at_cap_output_gains'] == EVALUATION_EPISODES for row in records)
        print(f'{condition}: {values_before.mean():.1f} to {values_after.mean():.1f} mean steps, '
              f'{caps_before} to {caps_after} fully capped of {len(records)} runs')


if __name__ == '__main__':
    main()
