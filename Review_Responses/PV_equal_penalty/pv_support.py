"""Shared photovoltaic control and evaluation operations."""

from collections.abc import Callable

import numpy as np
import torch


MAX_POWER = 1000.0
MIN_VOLTAGE = 0.0
MAX_VOLTAGE = 200.0
MATCHED_VOLTAGE_BOUNDARY_PENALTY = -1.0
VOLTAGE_SAMPLES_PER_VOLT = 5.0
VOLTAGE_SCALE = 200.0
CURRENT_SCALE = 9.0
STATE_SIZE = 4

KAN_NETWORK_WIDTHS = (2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20)
MLP_NETWORK_WIDTHS = (
    10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 150, 200, 300, 500, 750, 1000
)


def to_vector(values, dtype=float):
    array = np.asarray(values, dtype=dtype)
    if array.ndim == 0:
        return array.reshape(1)
    return array.reshape(-1)


def to_scalar(values):
    return float(to_vector(values)[0])


def state_normalisation(states):
    normalised = to_vector(states, dtype=float).copy()
    if normalised.size < 2:
        raise ValueError('PV state must contain voltage and current')
    normalised[0] /= VOLTAGE_SCALE
    normalised[1] /= CURRENT_SCALE
    return normalised


def step_power(action, voltage):
    action_value = to_scalar(action)
    new_voltage = to_scalar(voltage) + action_value
    return float(new_voltage), float(action_value)


def curve_series(values):
    return to_vector(values, dtype=float)


def find_power_curve(power_data, current_data, voltage):
    voltage_value = to_scalar(voltage)
    power_series = curve_series(power_data)
    current_series = curve_series(current_data)
    point_count = min(power_series.size, current_series.size)
    if point_count < 2:
        raise ValueError('PV lookup data require at least two points')

    position = voltage_value * VOLTAGE_SAMPLES_PER_VOLT
    if not np.isfinite(position):
        raise FloatingPointError(f'Non-finite voltage lookup position for {voltage_value} V')
    lower_index = int(np.clip(int(position), 0, point_count - 2))
    remainder = position % 1.0
    lower_power = power_series[lower_index]
    lower_current = current_series[lower_index]
    power = lower_power + remainder * (power_series[lower_index + 1] - lower_power)
    current = lower_current + remainder * (
        current_series[lower_index + 1] - lower_current
    )
    return float(power), float(current), float(power / MAX_POWER)


def reward_kan_training(ratio, previous_ratio, voltage):
    power_ratio = to_scalar(ratio)
    improvement_bonus = power_ratio**2 if power_ratio > to_scalar(previous_ratio) else 0.0
    voltage_penalty = (
        MATCHED_VOLTAGE_BOUNDARY_PENALTY if not MIN_VOLTAGE < to_scalar(voltage) < MAX_VOLTAGE else 0.0
    )
    return float(power_ratio + improvement_bonus + voltage_penalty)


def reward_mlp_training(ratio, previous_ratio, voltage):
    power_ratio = to_scalar(ratio)
    improved = power_ratio > to_scalar(previous_ratio) and power_ratio > 0
    improvement_bonus = power_ratio**2 if improved else 0.0
    voltage_penalty = -10.0 if not MIN_VOLTAGE < to_scalar(voltage) < MAX_VOLTAGE else 0.0
    return float(power_ratio + improvement_bonus + voltage_penalty)


def reward_matched_penalty_training(ratio, previous_ratio, voltage):
    power_ratio = to_scalar(ratio)
    improved = power_ratio > to_scalar(previous_ratio) and power_ratio > 0
    improvement_bonus = power_ratio**2 if improved else 0.0
    voltage_penalty = (
        MATCHED_VOLTAGE_BOUNDARY_PENALTY if not MIN_VOLTAGE < to_scalar(voltage) < MAX_VOLTAGE else 0.0
    )
    return float(power_ratio + improvement_bonus + voltage_penalty)


reward_mlp_matched_penalty_training = reward_matched_penalty_training


def reward_kan_evaluation(ratio, previous_ratio, voltage):
    power_ratio = to_scalar(ratio)
    improvement_bonus = power_ratio**2 if power_ratio > to_scalar(previous_ratio) else 0.0
    voltage_penalty = -10.0 if not MIN_VOLTAGE < to_scalar(voltage) < MAX_VOLTAGE else 0.0
    return float(power_ratio + improvement_bonus + voltage_penalty)


def reward_mlp_evaluation(ratio, previous_ratio, voltage):
    power_ratio = to_scalar(ratio)
    improvement_bonus = power_ratio**2 if power_ratio > to_scalar(previous_ratio) else 0.0
    voltage_penalty = -1.0 if not MIN_VOLTAGE < to_scalar(voltage) < MAX_VOLTAGE else 0.0
    return float(power_ratio + improvement_bonus + voltage_penalty)


def reward_interpolation(ratio, previous_ratio, voltage):
    return reward_kan_evaluation(ratio, previous_ratio, voltage)


def last_output(activations):
    if isinstance(activations, (list, tuple)):
        return activations[-1]
    return activations


def actor_output_array(actor_model, inputs):
    output = last_output(actor_model.forward(torch.from_numpy(inputs)))
    if isinstance(output, torch.Tensor):
        return output.detach().cpu().numpy().reshape(-1)
    return np.asarray(output).reshape(-1)


def step_agent(
    state,
    actor_model,
    power_data,
    current_data,
    previous_ratio,
    reward_function: Callable[[float, float, float], float],
    *,
    clip_voltage,
    scalar_action,
):
    state_vector = to_vector(state, dtype=float)
    if state_vector.size != STATE_SIZE:
        raise ValueError(f'Expected a PV state of length {STATE_SIZE}')
    output = actor_output_array(actor_model, state_normalisation(state_vector)[None, :])
    action = np.array([to_scalar(output)], dtype=float) if scalar_action else output.reshape(1, -1)
    new_voltage, voltage_delta = step_power(action[0], state_vector[0])
    power, current, new_ratio = find_power_curve(
        power_data,
        current_data,
        new_voltage,
    )
    reward = reward_function(new_ratio, previous_ratio, new_voltage)

    new_state = state_vector.copy()
    new_state[0] = (
        np.clip(new_voltage, MIN_VOLTAGE, MAX_VOLTAGE)
        if clip_voltage
        else new_voltage
    )
    new_state[1] = current
    new_state[2] = voltage_delta
    new_state[3] = new_ratio
    return new_state, action, float(reward), float(new_ratio), float(power)


def add_experience(replay_buffer, action, state, new_state, reward):
    action_vector = to_vector(action, dtype=float)
    transition = np.concatenate((
        action_vector,
        state_normalisation(state),
        state_normalisation(new_state),
        np.array([to_scalar(reward)], dtype=float),
    ))[None, :]
    return np.concatenate((replay_buffer, transition), axis=0)


def evaluate_actor_power(
    actor_model,
    power_data,
    current_data,
    reward_function,
    *,
    episodes=100,
    recorded_steps=50,
    clip_voltage,
    scalar_action,
):
    episode_scores = np.zeros(episodes)
    for episode in range(episodes):
        power_trace = np.zeros(recorded_steps)
        curve_index = int(np.random.randint(0, len(power_data)))
        power_curve = power_data[curve_index]
        current_curve = current_data[curve_index]
        start_voltage = np.random.ranf() * MAX_VOLTAGE
        power, current, ratio = find_power_curve(
            power_curve,
            current_curve,
            start_voltage,
        )
        state = np.array([start_voltage, current, 0, ratio])
        state, _, _, ratio, power = step_agent(
            state,
            actor_model,
            power_curve,
            current_curve,
            ratio,
            reward_function,
            clip_voltage=clip_voltage,
            scalar_action=scalar_action,
        )
        for step in range(recorded_steps):
            power_trace[step] = power
            state, _, _, ratio, power = step_agent(
                state,
                actor_model,
                power_curve,
                current_curve,
                ratio,
                reward_function,
                clip_voltage=clip_voltage,
                scalar_action=scalar_action,
            )
        power_trace /= np.amax(power_curve)
        episode_scores[episode] = power_trace.mean()
    return episode_scores.mean()


def job_setting(job_index, network_widths):
    widths = tuple(network_widths)
    return widths[job_index % len(widths)], job_index // len(widths)
