"""Compare action choices and critic rankings on common below-peak reset states."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import torch

from plot import BLUE, ORANGE, finish
from probe import GAMMA, PROBE_SEED, RETURN_HORIZON, common_draws, initial_states, inputs, rollout
from pv_support import VOLTAGE_SAMPLES_PER_VOLT
from train import FILTERS, PV_DIR, WIDTH, make_kan


def load_models(runs, seed, episode):
    path = runs / 'baseline' / f'seed_{seed}' / 'snapshots' / f'{episode:04d}.pt'
    actor, critic, target = make_kan([WIDTH], FILTERS, .001, .01, PV_DIR)
    for model, parameters in zip((actor, critic, target), torch.load(path, weights_only=True)):
        model.filter_params[:] = parameters
    return actor, critic


@torch.no_grad()
def action_scan(actor, critic, state, power, current, curve, action_grid):
    no_action_index = np.where(action_grid == 0)[0].item()
    q_curves = []
    realised_curves = []
    for action in action_grid:
        actions = np.full(len(curve), action)
        q_input = torch.cat((torch.from_numpy(actions[:, None]), inputs(state)), dim=1)
        q_curves.append(critic(q_input)[-1].numpy().ravel())
        _, _, _, rewards, _ = rollout(
            actor, state, power, current, curve, clip_voltage=True,
            steps=RETURN_HORIZON, first_action=actions,
        )
        realised_curves.append(rewards @ (GAMMA ** np.arange(RETURN_HORIZON)))
    q_curves = np.asarray(q_curves)
    realised_curves = np.asarray(realised_curves)
    return q_curves - q_curves[no_action_index], realised_curves - realised_curves[no_action_index]


def profile(runs, folder, episode):
    torch.set_num_threads(1)
    torch.set_default_device('cpu')
    power = np.load(PV_DIR / 'power_data.npy')
    current = np.load(PV_DIR / 'current_data.npy')
    curve, voltage = common_draws(power, PROBE_SEED, 256)
    state = initial_states(power, current, curve, voltage)
    peak = power[curve].argmax(axis=1) / VOLTAGE_SAMPLES_PER_VOLT
    selected = (voltage < peak - 15) & (voltage >= 10)
    case = np.flatnonzero(selected & (voltage >= 60) & (voltage <= 100))[0]
    case_curve = curve[case]
    first_v = voltage[case]

    figure, axes = plt.subplots(2, 2, figsize=(11, 8))
    action_grid = np.arange(-6., 6.5, .5)
    measurements = []
    for seed, colour in ((0, BLUE), (1, ORANGE)):
        actor, critic = load_models(runs, seed, episode)
        q, realised = action_scan(actor, critic, state[selected], power, current, curve[selected], action_grid)
        axis = axes[1, seed]
        axis.plot(action_grid, q.mean(axis=1), color=colour, lw=2, label='Critic estimate')
        axis.plot(action_grid, realised.mean(axis=1), color='#34373a', ls='--', lw=1.8,
                  label=f'{RETURN_HORIZON}-step realised return')
        axis.axhline(0, color='#788387', lw=.75)
        axis.axvline(0, color='#788387', lw=.75)
        axis.set(xlabel='Forced first action (V)', ylabel='Change in discounted reward')
        axis.set_title(f'Seed {seed} critic and realised preference', loc='left')
        axis.legend(fontsize=8)
        for action, predicted, empirical in zip(action_grid, q.mean(axis=1), realised.mean(axis=1)):
            measurements.append(dict(seed=seed, episode=episode, action=action,
                                     mean_relative_q=predicted, mean_relative_return=empirical,
                                     probe_states=int(selected.sum())))

        voltages, actions, score, _, _ = rollout(
            actor, state[case:case+1], power, current, curve[case:case+1],
            clip_voltage=False, steps=50,
        )
        label = f'Seed {seed}'
        axes[0, 0].plot(np.arange(51), np.r_[first_v, voltages.ravel()], color=colour, lw=2, label=label)
        axes[0, 1].plot(np.arange(1, 51), score.ravel(), color=colour, lw=2, label=label)
    axes[0, 0].axhline(peak[case], color='#788387', ls='--', label='Curve peak voltage')
    axes[0, 0].axhline(0., color='#788387', ls=':', label='Lower boundary')
    axes[0, 0].set(xlabel='Control step', ylabel='Voltage (V)')
    axes[0, 0].set_title('Voltage from an identical start', loc='left')
    axes[0, 1].set(xlabel='Control step', ylabel='Fraction of curve peak power')
    axes[0, 1].set_title('Power along that rollout', loc='left')
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].legend(fontsize=8)
    scan_limits = [axis.get_ylim() for axis in axes[1]]
    for axis in axes[1]:
        axis.set_ylim(min(limit[0] for limit in scan_limits), max(limit[1] for limit in scan_limits))
    finish(figure, f'Actor behaviour and critic rankings at episode {episode:,}',
           f'Example rollout on curve {case_curve} starts at {first_v:.1f} V. Action scans average '
           f'{selected.sum()} common reset states below the peak.',
           folder, f'actor_critic_episode_{episode}')
    with (folder / f'action_scan_episode_{episode}.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, measurements[0].keys())
        writer.writeheader()
        writer.writerows(measurements)


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=root / 'runs')
    parser.add_argument('--output', type=Path, default=root)
    parser.add_argument('--episode', type=int, default=250)
    args = parser.parse_args()
    profile(args.runs, args.output, args.episode)
