#!/usr/bin/env python3
"""Train and score the PV PhyKAN depth and filter-count experiments."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn as nn

from PhyKAN_Util_actorcritic import PhyKAN_actor, PhyKAN_critic
from pv_support import (
    KAN_NETWORK_WIDTHS,
    MAX_VOLTAGE,
    STATE_SIZE,
    add_experience,
    evaluate_actor_power,
    find_power_curve,
    job_setting,
    reward_matched_penalty_training as reward_pv_training,
    step_agent,
)


SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / 'HPC_Data' / 'Hyperparameter_Tuning' / 'KANs' / 'Architecture_Sweep'
ARCHITECTURES = {
    '1L_2filt': (1, 2),
    '2L_2filt': (2, 2),
    '2L_6filt': (2, 6),
}
RUNS_PER_WIDTH = 10
JOB_COUNT = len(KAN_NETWORK_WIDTHS) * RUNS_PER_WIDTH


def checkpoint_dir(results_dir, architecture, width, run):
    return results_dir / architecture / f'N={width}, run {run}'


def train_run(architecture, job_index, results_dir=RESULTS_DIR, *, episodes=2000):
    if not 0 <= job_index < JOB_COUNT:
        raise ValueError(f'Job index must be between 0 and {JOB_COUNT - 1}')
    width, run = job_setting(job_index, KAN_NETWORK_WIDTHS)
    output_dir = checkpoint_dir(results_dir, architecture, width, run)
    if output_dir.is_dir():
        print(f'{architecture}, N={width}, run {run} already completed')
        return

    torch.set_default_device('cpu')
    low_vals = np.load(SCRIPT_DIR / 'LowFilterVals.npy')
    high_vals = np.load(SCRIPT_DIR / 'HighFilterVals.npy')
    power_data = np.load(SCRIPT_DIR / 'power_data.npy')
    current_data = np.load(SCRIPT_DIR / 'current_data.npy')

    hidden_layers, filters_per_edge = ARCHITECTURES[architecture]
    hidden_widths = [width] * hidden_layers
    action_size = 1
    actor_shape = [STATE_SIZE, *hidden_widths, action_size]
    critic_shape = [action_size + STATE_SIZE, *hidden_widths, 1]
    critic_network = PhyKAN_critic(critic_shape, filters_per_edge, low_vals, high_vals, lr=1e-2)
    actor_network = PhyKAN_actor(
        actor_shape, filters_per_edge, low_vals, high_vals, load_model=critic_network, lr=1e-3
    )
    prediction_network = PhyKAN_critic(critic_shape, filters_per_edge, low_vals, high_vals)
    for layer in range(critic_network.Nlayers):
        prediction_network.filter_params[layer] = nn.Parameter(
            critic_network.filter_params[layer].detach().clone()
        )

    gamma = 0.75
    update_tau = 0.001
    state_start = action_size
    next_state_start = state_start + STATE_SIZE
    reward_column = next_state_start + STATE_SIZE
    replay_buffer = np.zeros((1, reward_column + 1))

    print(f'Training {architecture}, N={width}, run {run}', flush=True)
    for episode in range(episodes):
        curve_index = int(np.random.randint(0, len(power_data)))
        power_curve = power_data[curve_index]
        current_curve = current_data[curve_index]
        start_voltage = float(np.random.ranf() * MAX_VOLTAGE)
        _, current, ratio = find_power_curve(power_curve, current_curve, start_voltage)
        state = np.array([start_voltage, current, 0.0, ratio], dtype=float)

        # Keep the first transition in the original replay buffer's reserved row.
        new_state, action, reward, ratio, _ = step_agent(
            state, actor_network, power_curve, current_curve, ratio, reward_pv_training,
            clip_voltage=True, scalar_action=True,
        )
        replay_buffer[:1] = add_experience(replay_buffer[:0], action, state, new_state, reward)
        state = new_state

        episode_reward = 0.0
        for step in range(50):
            new_state, action, reward, ratio, _ = step_agent(
                state, actor_network, power_curve, current_curve, ratio, reward_pv_training,
                clip_voltage=True, scalar_action=True,
            )
            replay_buffer = add_experience(replay_buffer, action, state, new_state, reward)
            batch_indices = np.random.randint(0, len(replay_buffer), min(50, len(replay_buffer)))
            batch_indices = np.concatenate(([-1], batch_indices))
            current_inputs = torch.from_numpy(replay_buffer[batch_indices, :next_state_start])
            with torch.no_grad():
                next_states = torch.from_numpy(replay_buffer[batch_indices, next_state_start:reward_column])
                next_actions = actor_network(next_states)[-1]
                next_inputs = torch.cat((next_actions, next_states), dim=1)
                next_q = prediction_network(next_inputs)[-1]
                rewards = torch.from_numpy(replay_buffer[batch_indices, reward_column]).unsqueeze(-1)
                targets = (rewards + gamma * next_q).float()
            critic_network.train(current_inputs, targets)
            with torch.no_grad():
                for layer in range(prediction_network.Nlayers):
                    updated = (
                        prediction_network.filter_params[layer].detach() * (1 - update_tau)
                        + update_tau * critic_network.filter_params[layer].detach()
                    )
                    prediction_network.filter_params[layer] = nn.Parameter(updated)
            actor_network.train_actor_critic(current_inputs[:, state_start:])
            state = new_state
            episode_reward += reward
        print(episode, episode_reward)

    # Publish all three checkpoints together so a retry can detect a completed job.
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temporary_dir:
        checkpoints = Path(temporary_dir) / 'checkpoints'
        checkpoints.mkdir()
        torch.save(actor_network, checkpoints / 'actor.pt')
        torch.save(critic_network, checkpoints / 'critic.pt')
        torch.save(prediction_network, checkpoints / 'prediction.pt')
        try:
            checkpoints.rename(output_dir)
        except OSError:
            if not output_dir.is_dir():
                raise


def evaluate_runs(architecture, results_dir=RESULTS_DIR):
    torch.set_default_device('cpu')
    power_data = np.load(SCRIPT_DIR / 'power_data.npy')
    current_data = np.load(SCRIPT_DIR / 'current_data.npy')
    scores = np.zeros((len(KAN_NETWORK_WIDTHS), RUNS_PER_WIDTH))

    with torch.no_grad():
        for width_index, width in enumerate(KAN_NETWORK_WIDTHS):
            for run in range(RUNS_PER_WIDTH):
                np.random.seed(run)
                actor_path = checkpoint_dir(results_dir, architecture, width, run) / 'actor.pt'
                actor_network = torch.load(actor_path, map_location='cpu', weights_only=False)
                score = evaluate_actor_power(
                    actor_network, power_data, current_data, reward_pv_training,
                    clip_voltage=False, scalar_action=False,
                )
                scores[width_index, run] = score
                print(f'{architecture}, N={width}, run {run}: {score}', flush=True)

    score_path = results_dir / architecture / 'scores.npy'
    np.save(score_path, scores)
    print(f'Saved {score_path}')
    return scores


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    train_parser = commands.add_parser('train', help='Train one width and run')
    train_parser.add_argument('architecture', choices=ARCHITECTURES)
    train_parser.add_argument('job_index', type=int, help=f'Job index from 0 to {JOB_COUNT - 1}')
    evaluate_parser = commands.add_parser('evaluate', help='Score a completed architecture sweep')
    evaluate_parser.add_argument('architecture', choices=ARCHITECTURES)
    args = parser.parse_args()

    if args.command == 'train':
        if not 0 <= args.job_index < JOB_COUNT:
            train_parser.error(f'job_index must be between 0 and {JOB_COUNT - 1}')
        train_run(args.architecture, args.job_index)
    else:
        evaluate_runs(args.architecture)
