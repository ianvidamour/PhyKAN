"""Measure action sensitivity and compare the paired PPO initialisation runs."""

import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd
import torch

import KAN_CartPole_continuous_PPO as ppo
from analyse_ppo_action_noise import plot_sweep, training_metrics
from diagnose_ppo_critic import KAN_WIDTH, normalised_batch
from run_ppo_action_noise import DEFAULT_OUTPUT as CONTROL_RUNS, run_folder as noise_run_folder
from run_ppo_actor_initialisation import (
    CONTROL_SENSITIVITY, DEFAULT_OUTPUT, INITIAL_ACTION_STD, SEEDS, SENSITIVITIES, run_folder,
)


def initial_slopes(seed, sensitivity, states, low_vals, high_vals):
    """Recreate the trainer's seeded initialisation and measure d(action)/d(state)."""
    torch.manual_seed(seed)
    shape = [4, KAN_WIDTH, KAN_WIDTH, KAN_WIDTH, 1]
    actor = ppo.PhyKAN_actor(shape, ppo.FILTERS_PER_UNIT, low_vals, high_vals, lr=0.001)
    # The training code builds the critic before drawing the actor's orthogonal matrices.
    ppo.PhyKAN_critic(shape, ppo.FILTERS_PER_UNIT, low_vals, high_vals, lr=0.001)
    with torch.random.fork_rng(devices=[]):
        ppo.orthogonal_initial_sensitivity(actor, sensitivity, tune_cutoffs=True)

    origin = torch.zeros((1, 4), requires_grad=True)
    origin_slope, = torch.autograd.grad(actor(origin)[-1].sum(), origin)
    inputs = normalised_batch(states).requires_grad_()
    reset_slopes, = torch.autograd.grad(actor(inputs)[-1].tanh().sum(), inputs)
    return {
        'origin_pre_tanh_slope_norm': origin_slope.norm().item(),
        'median_reset_action_sensitivity': reset_slopes.norm(dim=1).median().item(),
        'median_reset_pole_angle_slope': reset_slopes[:, 2].median().item(),
        'median_reset_pole_angular_velocity_slope': reset_slopes[:, 3].median().item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control-dir', type=Path, default=CONTROL_RUNS)
    parser.add_argument('--results-dir', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    directory = Path(__file__).resolve().parent
    low_vals = np.load(directory / 'LowFilterVals.npy', allow_pickle=False)
    high_vals = np.load(directory / 'HighFilterVals.npy', allow_pickle=False)
    resets = np.random.default_rng(2027).uniform(-0.05, 0.05, (32, 4))

    rows = []
    for sensitivity in sorted((*SENSITIVITIES, CONTROL_SENSITIVITY)):
        for seed in SEEDS:
            folder = (noise_run_folder(args.control_dir, INITIAL_ACTION_STD, seed)
                      if sensitivity == CONTROL_SENSITIVITY else run_folder(args.results_dir, sensitivity, seed))
            slopes = initial_slopes(seed, sensitivity, resets, low_vals, high_vals)
            recorded_slopes = re.findall(r'input slope norm=([0-9.]+)', (folder / 'training.log').read_text())
            if not recorded_slopes or not np.isclose(float(recorded_slopes[-1]),
                                                       slopes['origin_pre_tanh_slope_norm'], atol=1e-6):
                raise ValueError(f'Initial slope differs from training log in {folder}')
            metrics = training_metrics(folder, seed, INITIAL_ACTION_STD)
            rows.append({'requested_initial_layer_sensitivity': sensitivity, **metrics, **slopes})
    results = pd.DataFrame(rows)
    results.to_csv(args.results_dir / 'seed_results.csv', index=False)
    plot_sweep(results, args.results_dir / 'ppo_actor_initialisation.png',
               setting='requested_initial_layer_sensitivity', legend='Initial layer sensitivity',
               xlabel='Requested initial layer sensitivity')


if __name__ == '__main__':
    main()
