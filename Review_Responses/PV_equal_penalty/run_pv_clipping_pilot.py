#!/usr/bin/env python3
"""Compare clipped and unclipped PV training under the shared −1 reward."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys

import numpy as np
import torch


PV_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PV_DIR / 'PV_LR_Tuning'))

from pv_lr_models import REWARD, make_kan, make_mlp, update_kan, update_mlp
from pv_support import MAX_VOLTAGE, MIN_VOLTAGE, STATE_SIZE, add_experience, find_power_curve, step_agent
from run_pv_lr_followups import actor_parameters, write_json


# Depth, filters per edge, width, actor learning rate, critic learning rate.
MODELS = {
    'PhyKAN': (1, 6, 20, 1e-3, 3e-3),
    'MLP': (2, None, 39, 1e-4, 1e-3),
}
TUNED_MODELS = {
    'PhyKAN': (1, 2, 20, 1e-3, 3e-2),
    'MLP': (1, None, 100, 1e-3, 1e-2),
}
RECORDED_STEPS = 50


def start_episode(rng, power_data, current_data):
    curve = rng.randint(len(power_data))
    power_curve = power_data[curve]
    current_curve = current_data[curve]
    voltage = rng.random_sample() * MAX_VOLTAGE
    _, current, ratio = find_power_curve(power_curve, current_curve, voltage)
    state = np.array([voltage, current, 0.0, ratio])
    return state, power_curve, current_curve


@torch.no_grad()
def evaluate(actor, power_data, current_data, seed, episodes):
    # Use the original evaluator's first 50 post-action samples and curve normalisation.
    rng = np.random.RandomState(seed)
    power_ratios = np.zeros((episodes, RECORDED_STEPS))
    voltages = np.zeros_like(power_ratios)
    for episode in range(episodes):
        state, power_curve, current_curve = start_episode(rng, power_data, current_data)
        peak_power = power_curve.max()
        for step in range(RECORDED_STEPS):
            state, _, _, _, power = step_agent(
                state, actor, power_curve, current_curve, state[3], REWARD,
                clip_voltage=False, scalar_action=False,
            )
            power_ratios[episode, step] = power / peak_power
            voltages[episode, step] = state[0]
    if not np.isfinite(power_ratios).all() or not np.isfinite(voltages).all():
        raise FloatingPointError('Non-finite evaluation power or voltage')
    outside = (voltages < MIN_VOLTAGE) | (voltages > MAX_VOLTAGE)
    return {
        'normalised_power': float(power_ratios.mean()),
        'out_of_range_step_fraction': float(outside.mean()),
        'episode_fraction_with_excursion': float(outside.any(axis=1).mean()),
        'min_voltage': float(voltages.min()),
        'max_voltage': float(voltages.max()),
    }


def run_trial(job):
    model, settings, clip_voltage, seed, episodes, evaluation_episodes, output_dir = job
    depth, filters, width, actor_lr, critic_lr = settings
    torch.set_num_threads(1)
    torch.set_default_device('cpu')
    torch.set_default_dtype(torch.float64 if filters is None else torch.float32)
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    evaluation_seed = 3000 + seed

    power_data = np.load(PV_DIR / 'power_data.npy')
    current_data = np.load(PV_DIR / 'current_data.npy')
    hidden_widths = [width] * depth
    if filters is None:
        actor, critic, prediction = make_mlp(hidden_widths, actor_lr, critic_lr)
        update = update_mlp
        parameters = actor.weights + actor.biases
    else:
        actor, critic, prediction = make_kan(hidden_widths, filters, actor_lr, critic_lr, PV_DIR)
        update = update_kan
        parameters = actor.filter_params
    count = sum(parameter.numel() for parameter in parameters)
    if count != actor_parameters(depth, filters, width):
        raise ValueError(f'Unexpected actor parameter count for {model}: {count}')

    path = output_dir / f'{model}_{"clipped" if clip_voltage else "unclipped"}_seed{seed}.json'
    result = {
        'model': model,
        'hidden_layers': depth,
        'filters_per_edge': filters,
        'width': width,
        'actor_parameters': count,
        'clip_training_voltage': clip_voltage,
        'clip_evaluation_voltage': False,
        'boundary_penalty': -1.0,
        'actor_lr': actor_lr,
        'critic_lr': critic_lr,
        'training_seed': seed,
        'evaluation_seed': evaluation_seed,
        'training_episodes': episodes,
        'evaluation_episodes': evaluation_episodes,
        'recorded_steps': RECORDED_STEPS,
    }
    try:
        result['initial_evaluation'] = evaluate(actor, power_data, current_data,
                                                evaluation_seed, evaluation_episodes)
        next_state_start = 1 + STATE_SIZE
        reward_column = next_state_start + STATE_SIZE
        replay_buffer = np.zeros((1, reward_column + 1))
        for episode in range(episodes):
            state, power_curve, current_curve = start_episode(rng, power_data, current_data)
            new_state, action, reward, _, _ = step_agent(
                state, actor, power_curve, current_curve, state[3], REWARD,
                clip_voltage=clip_voltage, scalar_action=True,
            )
            replay_buffer[:1] = add_experience(replay_buffer[:0], action, state, new_state, reward)
            state = new_state
            for step in range(RECORDED_STEPS):
                new_state, action, reward, _, _ = step_agent(
                    state, actor, power_curve, current_curve, state[3], REWARD,
                    clip_voltage=clip_voltage, scalar_action=True,
                )
                replay_buffer = add_experience(replay_buffer, action, state, new_state, reward)
                indices = rng.randint(len(replay_buffer), size=min(50, len(replay_buffer)))
                batch = torch.from_numpy(replay_buffer[np.concatenate(([-1], indices))])
                losses = update(actor, critic, prediction, batch[:, :next_state_start],
                                batch[:, next_state_start:reward_column], batch[:, -1:])
                if not np.isfinite(losses).all():
                    raise FloatingPointError(f'Non-finite loss at episode {episode + 1}, step {step + 1}')
                state = new_state
        result['final_evaluation'] = evaluate(actor, power_data, current_data,
                                              evaluation_seed, evaluation_episodes)
    except FloatingPointError as error:
        result['error'] = str(error)
    write_json(path, result)
    print(f'{path.name}: {result.get("final_evaluation", result.get("error"))}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=int, default=150)
    parser.add_argument('--evaluation-episodes', type=int, default=100)
    parser.add_argument('--seeds', type=int, nargs='+', default=(20, 21, 22))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--model-pair', choices=('pilot', 'tuned'), default='pilot')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)

    models = MODELS if args.model_pair == 'pilot' else TUNED_MODELS
    jobs = [
        (model, settings, clip_voltage, seed, args.episodes, args.evaluation_episodes, args.output_dir)
        for (model, settings), clip_voltage, seed in product(models.items(), (True, False), args.seeds)
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for _ in pool.map(run_trial, jobs):
            pass


if __name__ == '__main__':
    main()
