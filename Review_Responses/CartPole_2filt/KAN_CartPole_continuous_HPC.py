#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun  4 14:35:33 2025

@author: ian
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from CartPole_env import CartpoleEnvironment
from cartpole_support import MAX_EPISODE_STEPS, normalise_state
from PhyKAN_Util_actorcritic import PhyKAN_actor, PhyKAN_critic

NETWORK_WIDTHS = [5, 6, 7, 8, 9, 10, 15, 20, 25, 30]
Ns = NETWORK_WIDTHS
RUNS_PER_WIDTH = 10
N_jobs = RUNS_PER_WIDTH * len(NETWORK_WIDTHS)
N_episodes = 1000
DISCOUNT_FACTOR = 0.95
TARGET_UPDATE_RATE = 0.001
REPLAY_BUFFER_CAPACITY = 100000
REPLAY_BUFFER_RETENTION = 10000
BATCH_SIZE = 50
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / 'DDPG_Results'


def result_paths(inp, output_dir):
    width = NETWORK_WIDTHS[inp % len(NETWORK_WIDTHS)]
    run = inp // len(NETWORK_WIDTHS)
    suffix = f'Continous, N={width}, Run={run}'
    return (
        output_dir / f'Actor Network 2filt, CartPole {suffix}.pt',
        output_dir / f'Critic Network 2filt, CartPole {suffix}.pt',
        output_dir / f'Trial Lengths, CartPole 2filt {suffix}.npy',
    )

def state_normalisation(state):
    return normalise_state(state)

def train(inp, output_dir, report_progress=False):
    device = 'cpu'
    torch.set_default_device(device)

    source_dir = Path(__file__).resolve().parent
    low_vals = np.load(source_dir / 'LowFilterVals.npy')
    high_vals = np.load(source_dir / 'HighFilterVals.npy')
    env = CartpoleEnvironment()

    network_width = NETWORK_WIDTHS[inp % len(NETWORK_WIDTHS)]
    actor_shape = [4, network_width, network_width, network_width, 1]
    critic_shape = [5, network_width, network_width, network_width, 1]

    critic_model = PhyKAN_critic(critic_shape, 2, low_vals, high_vals, lr=1e-2)
    actor_model = PhyKAN_actor(actor_shape, 2, low_vals, high_vals, load_model=critic_model, lr=1e-3)
    prediction_network = PhyKAN_critic(critic_shape, 2, low_vals, high_vals, lr=1e-2)
    for layer in range(critic_model.Nlayers):
        prediction_network.filter_params[layer] = torch.clone(
            critic_model.filter_params[layer]
        )

    replay_buffer = np.zeros((1, 10))
    trial_lengths = np.zeros(N_episodes, dtype=np.int64)

    for episode in range(N_episodes):
        if len(replay_buffer) > REPLAY_BUFFER_CAPACITY:
            replay_buffer = replay_buffer[-REPLAY_BUFFER_RETENTION:]

        x, xdot, theta, thetadot, upright = env.reset()
        state = np.array([x, xdot, theta, thetadot]).flatten()
        inputs = normalise_state(state)[None, :]
        action = actor_model.forward(torch.from_numpy(inputs))[-1]
        xnew, xdotnew, thetanew, thetadotnew, upright, reward = env.step_environment(
            action.squeeze().detach().numpy(),
            x,
            xdot,
            theta,
            thetadot,
            upright,
        )
        new_state = np.array([xnew, xdotnew, thetanew, thetadotnew]).reshape(-1)
        buffer_entry = np.concatenate((
            [action.squeeze().detach().numpy()],
            normalise_state(state),
            normalise_state(new_state),
            [reward],
        ))
        replay_buffer[0] = buffer_entry
        state = new_state
        executed_steps = 1
        for step_index in range(1, MAX_EPISODE_STEPS):
            if not upright:
                break

            inputs = normalise_state(state)[None, :]
            action = actor_model.forward(torch.from_numpy(inputs))[-1]
            xnew, xdotnew, thetanew, thetadotnew, upright, reward = env.step_environment(
                action.detach().numpy(),
                xnew,
                xdotnew,
                thetanew,
                thetadotnew,
                upright,
            )
            new_state = np.array([xnew, xdotnew, thetanew, thetadotnew]).reshape(-1)
            executed_steps += 1
            buffer_entry = np.concatenate((
                [action.squeeze().detach().numpy()],
                normalise_state(state),
                normalise_state(new_state),
                reward.flatten(),
            ))[None, :]
            replay_buffer = np.concatenate((replay_buffer, buffer_entry), axis=0)

            sample_count = min(BATCH_SIZE, len(replay_buffer))
            sample_indices = np.random.randint(0, len(replay_buffer), sample_count)
            current_inputs = torch.from_numpy(replay_buffer[sample_indices, :5])
            new_states = torch.from_numpy(replay_buffer[sample_indices, 5:9])
            new_action = actor_model.forward(new_states)[-1]
            target_inputs = torch.cat((new_action, new_states), dim=1)
            next_values = prediction_network.forward(target_inputs)[-1]
            targets = (
                torch.from_numpy(replay_buffer[sample_indices, -1]).unsqueeze(-1)
                + DISCOUNT_FACTOR * next_values
            ).float()
            critic_model.train(
                current_inputs.float(),
                targets.float(),
                penalty=True,
                lamda=1e-4,
            )
            with torch.no_grad():
                for layer in range(prediction_network.Nlayers):
                    prediction_network.filter_params[layer] = (
                        prediction_network.filter_params[layer]
                        * (1 - TARGET_UPDATE_RATE)
                        + TARGET_UPDATE_RATE * critic_model.filter_params[layer]
                    )
            actor_model.train_actor_critic(current_inputs[:, 1:])

            state = new_state

        trial_lengths[episode] = executed_steps
        if report_progress and (episode + 1) % 100 == 0:
            mean = trial_lengths[episode - 99:episode + 1].mean()
            print(f'{episode + 1}/{N_episodes} episodes, last 100 mean length {mean:.1f}', flush=True)
    actor_path, critic_path, trial_path = result_paths(inp, output_dir)
    with TemporaryDirectory(dir=output_dir) as temporary:
        staged_actor, staged_critic, staged_trial = result_paths(inp, Path(temporary))
        torch.save(actor_model, staged_actor)
        torch.save(critic_model, staged_critic)
        np.save(staged_trial, trial_lengths)
        # The trial file is the completion marker. Publish it after both models.
        trial_path.unlink(missing_ok=True)
        staged_actor.replace(actor_path)
        staged_critic.replace(critic_path)
        staged_trial.replace(trial_path)


def main():
    parser = argparse.ArgumentParser(description='Train the two-filter CartPole DDPG models.')
    parser.add_argument('--job', type=int, choices=range(N_jobs), metavar='INDEX')
    parser.add_argument('--threads', type=int, help='Number of Torch threads per job')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    if args.threads is not None:
        if args.threads < 1:
            parser.error('threads must be positive')
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    jobs = range(N_jobs) if args.job is None else (args.job,)
    for inp in jobs:
        train(inp, args.output_dir, report_progress=args.job is not None)


if __name__ == '__main__':
    main()
