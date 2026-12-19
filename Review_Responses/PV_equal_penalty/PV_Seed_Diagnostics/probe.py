"""Measure frozen actors and critics on identical PV curve draws."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from train import CRITIC_ACTION_SCALE, FILTERS, PV_DIR, WIDTH, scale_critic_action
from pv_lr_models import GAMMA, make_kan
from pv_support import (
    CURRENT_SCALE, MAX_POWER, MAX_VOLTAGE, MIN_VOLTAGE, VOLTAGE_SAMPLES_PER_VOLT,
    VOLTAGE_SCALE,
)


PROBE_SEED = 41000
EVALUATION_STEPS = 50
RETURN_HORIZON = 25
ACTION_PERTURBATION = 0.5


def lookup(table, curve, voltage):
    position = voltage * VOLTAGE_SAMPLES_PER_VOLT
    index = np.clip(position.astype(int), 0, table.shape[1] - 2)
    left = table[curve, index]
    return left + (position % 1.0) * (table[curve, index + 1] - left)


def inputs(state):
    normalised = state.copy()
    normalised[:, 0] /= VOLTAGE_SCALE
    normalised[:, 1] /= CURRENT_SCALE
    return torch.from_numpy(normalised)


def initial_states(power, current, curve, voltage):
    ratio = lookup(power, curve, voltage) / MAX_POWER
    amperes = lookup(current, curve, voltage)
    return np.column_stack((voltage, amperes, np.zeros(len(curve)), ratio))


def transition(state, action, power, current, curve, *, clip_voltage):
    voltage = state[:, 0] + action
    watts = lookup(power, curve, voltage)
    ratio = watts / MAX_POWER
    amperes = lookup(current, curve, voltage)
    boundary = (voltage <= MIN_VOLTAGE) | (voltage >= MAX_VOLTAGE)
    improvement = (ratio > state[:, 3]) & (ratio > 0)
    reward = ratio + np.where(improvement, ratio**2, 0.) - boundary
    if clip_voltage:
        voltage = np.clip(voltage, MIN_VOLTAGE, MAX_VOLTAGE)
    return np.column_stack((voltage, amperes, action, ratio)), watts, reward, boundary


def common_draws(power, seed, count):
    rng = np.random.RandomState(seed)
    draws = [(rng.randint(len(power)), rng.random_sample() * MAX_VOLTAGE) for _ in range(count)]
    curve, voltage = zip(*draws)
    return np.array(curve), np.array(voltage)


@torch.no_grad()
def rollout(actor, state, power, current, curve, *, clip_voltage, steps, first_action=None):
    shape = (len(state), steps)
    voltages, actions, normalised_power, rewards, boundaries = [np.empty(shape) for _ in range(5)]
    peak = power[curve].max(axis=1)
    for step in range(steps):
        action = actor(inputs(state))[-1].numpy().ravel()
        if step == 0 and first_action is not None:
            action = first_action
        state, watts, reward, boundary = transition(
            state, action, power, current, curve, clip_voltage=clip_voltage
        )
        voltages[:, step] = state[:, 0]
        actions[:, step] = action
        normalised_power[:, step] = watts / peak
        rewards[:, step] = reward
        boundaries[:, step] = boundary
    return voltages, actions, normalised_power, rewards, boundaries


def snapshot_metrics(actor, critic, state, power, current, curve, *, action_scale=1.0):
    voltages, actions, score, _, boundaries = rollout(
        actor, state, power, current, curve, clip_voltage=False, steps=EVALUATION_STEPS
    )
    state_tensor = inputs(state)
    with torch.no_grad():
        greedy_action = actor(state_tensor)[-1]
    action_tensor = greedy_action.detach().requires_grad_()
    critic_inputs = torch.cat((action_tensor, state_tensor), dim=1)
    q_on_action = critic(critic_inputs)[-1]
    dq_da, = torch.autograd.grad(q_on_action.sum(), action_tensor)
    dq_da = dq_da.detach().numpy().ravel()
    a = action_tensor.detach().numpy().ravel()

    # Compare the critic's local preference with a finite first-action perturbation,
    # continuing with the same frozen actor under the training transition thereafter.
    candidate_actions = (a, a - ACTION_PERTURBATION, a + ACTION_PERTURBATION,
                         np.full_like(a, -2.0), np.full_like(a, 2.0))
    candidate_action = np.concatenate(candidate_actions)
    candidate_state = np.tile(state, (len(candidate_actions), 1))
    candidate_curve = np.tile(curve, len(candidate_actions))
    _, _, _, rewards, _ = rollout(
        actor, candidate_state, power, current, candidate_curve, clip_voltage=True,
        steps=RETURN_HORIZON, first_action=candidate_action,
    )
    discounted = (rewards @ (GAMMA ** np.arange(RETURN_HORIZON))).reshape(len(candidate_actions), -1)
    q_actual = q_on_action.detach().numpy().ravel()
    error = q_actual - discounted[0]
    improvement = discounted[2] - discounted[1]
    informative = np.abs(improvement) >= 0.005
    effective_gradient = dq_da - 1e-4 * np.sign(a)
    agreement = np.sign(effective_gradient[informative]) == np.sign(improvement[informative])
    with torch.no_grad():
        candidate_input = torch.cat((torch.from_numpy(candidate_action[:, None]), inputs(candidate_state)), dim=1)
        candidate_q = critic(candidate_input)[-1].numpy().reshape(len(candidate_actions), -1)
    q_preference = candidate_q[2] - candidate_q[1]
    wide_return_preference = discounted[4] - discounted[3]
    wide_q_preference = candidate_q[4] - candidate_q[3]
    wide_informative = np.abs(wide_return_preference) >= 0.01
    peak_voltage = power[curve].argmax(axis=1) / VOLTAGE_SAMPLES_PER_VOLT
    below = state[:, 0] < peak_voltage - 15
    above = state[:, 0] > peak_voltage + 15
    below_positive_better = below & (wide_return_preference >= 0.01)

    return {
        'power_fraction': score.mean(),
        'power_below_60_fraction': (score.mean(axis=1) < 0.6).mean(),
        'boundary_fraction': boundaries.mean(),
        'mean_abs_action': np.abs(actions).mean(),
        'final_voltage_mae': np.abs(voltages[:, -1] - peak_voltage).mean(),
        'first_abs_action': np.abs(a).mean(),
        'first_action_below_peak': a[below].mean(),
        'first_action_above_peak': a[above].mean(),
        'fraction_toward_peak': np.concatenate((a[below] > 0, a[above] < 0)).mean(),
        'action_input_saturated_fraction': (np.abs(a) / action_scale >= 3).mean(),
        'median_abs_dq_da': np.median(np.abs(dq_da)),
        'weak_dq_da_fraction': (np.abs(dq_da) < 1e-4).mean(),
        'critic_mean_q': q_actual.mean(),
        'mean_discounted_realised_return': discounted[0].mean(),
        'q_bias': error.mean(),
        'q_rmse': np.sqrt(np.mean(error**2)),
        'informative_action_states': informative.sum(),
        'gradient_return_direction_agreement': agreement.mean() if agreement.size else np.nan,
        'finite_q_return_direction_agreement': (
            (np.sign(q_preference[informative]) == np.sign(improvement[informative])).mean()
            if informative.any() else np.nan
        ),
        'wide_q_return_direction_agreement': (
            (np.sign(wide_q_preference[wide_informative]) ==
             np.sign(wide_return_preference[wide_informative])).mean()
            if wide_informative.any() else np.nan
        ),
        'below_peak_positive_better_count': below_positive_better.sum(),
        'below_peak_positive_preferred_when_better': (
            (wide_q_preference[below_positive_better] > 0).mean()
            if below_positive_better.any() else np.nan
        ),
    }


def measure(runs, output, count, seeds, conditions):
    torch.set_num_threads(1)
    torch.set_default_device('cpu')
    power = np.load(PV_DIR / 'power_data.npy')
    current = np.load(PV_DIR / 'current_data.npy')
    curve, voltage = common_draws(power, PROBE_SEED, count)
    state = initial_states(power, current, curve, voltage)
    rows = []
    previous = {}
    if output.is_file():
        with output.open() as file:
            previous = {(r['condition'], int(r['seed']), int(r['episode'])): r
                        for r in csv.DictReader(file)
                        if int(r.get('probe_count', 0)) == count and
                        int(r.get('probe_seed', 0)) == PROBE_SEED}
    for run in sorted(runs.glob('*/seed_*')):
        condition = run.parent.name
        seed = int(run.name.removeprefix('seed_'))
        if (seeds and seed not in seeds) or (conditions and condition not in conditions):
            continue
        actor, critic, target = make_kan([WIDTH], FILTERS, 0.001, 0.01, PV_DIR)
        action_scale = 1.0
        if condition == 'scaled_critic_action':
            scale_critic_action(critic)
            action_scale = CRITIC_ACTION_SCALE
        for path in sorted((run / 'snapshots').glob('*.pt')):
            key = (condition, seed, int(path.stem))
            if key in previous:
                rows.append(previous[key])
                continue
            try:
                snapshot = torch.load(path, weights_only=True)
            except (EOFError, RuntimeError):  # A writer may still be publishing a checkpoint.
                continue
            for model, layers in zip((actor, critic, target), snapshot):
                model.filter_params[:] = layers
            row = dict(condition=condition, seed=seed, episode=int(path.stem),
                       probe_count=count, probe_seed=PROBE_SEED)
            row.update(snapshot_metrics(actor, critic, state, power, current, curve,
                                        action_scale=action_scale))
            rows.append(row)
    if not rows:
        raise ValueError(f'No snapshots under {runs}')
    with output.open('w', newline='') as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=Path(__file__).parent / 'runs')
    parser.add_argument('--output', type=Path, default=Path(__file__).parent / 'checkpoint_probes.csv')
    parser.add_argument('--count', type=int, default=256)
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--conditions', nargs='+')
    args = parser.parse_args()
    measure(args.runs, args.output, args.count, args.seeds, args.conditions)
