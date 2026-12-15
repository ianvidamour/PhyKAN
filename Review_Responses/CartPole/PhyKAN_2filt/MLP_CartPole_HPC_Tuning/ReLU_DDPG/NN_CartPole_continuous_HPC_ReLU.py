#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train the ReLU MLP baseline on continuous CartPole."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from CartPole_env import CartpoleEnvironment
from cartpole_support import save_ddpg_result


ACTIVATION_NAME = 'ReLU'
NETWORK_WIDTHS = [20, 30, 40, 50, 75, 100, 125, 150, 200, 250]
RUNS_PER_WIDTH = 10
EPISODE_COUNT = 1000
MAX_EPISODE_STEPS = 500
REPLAY_BUFFER_CAPACITY = 100000
REPLAY_BUFFER_RETENTION = 10000
BATCH_SIZE = 50
DISCOUNT_FACTOR = 0.95
TARGET_UPDATE_RATE = 0.001
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / 'Model_Data'


class ReLUCriticNet(nn.Module):
    def __init__(self, input_shape, lr, actfn=None, lossfn=None):
        super().__init__()
        self.Nlayers = len(input_shape) - 1
        self.weights = []
        self.biases = []
        for layer in range(self.Nlayers):
            weights = (2 * np.sqrt(
                6 / (input_shape[layer] + input_shape[layer + 1])
            )) * (torch.rand((input_shape[layer], input_shape[layer + 1])) - 0.5)
            biases = torch.zeros(input_shape[layer + 1])
            weights.requires_grad = True
            biases.requires_grad = True
            self.weights.append(weights)
            self.biases.append(biases)
        self.optimiser = optim.Adam(self.weights + self.biases, lr=lr)
        self.actfn = nn.ReLU() if actfn is None else actfn
        self.lossfn = nn.MSELoss() if lossfn is None else lossfn

    def forward(self, x):
        h = torch.matmul(x, self.weights[0]) + self.biases[0]
        activation = self.actfn(h)
        for layer in range(1, self.Nlayers):
            h = torch.matmul(activation, self.weights[layer]) + self.biases[layer]
            activation = self.actfn(h)
        return h

    def train(self, x, y):
        self.optimiser.zero_grad()
        prediction = self.forward(x)
        loss = self.lossfn(prediction, y)
        loss.backward()
        self.optimiser.step()
        return loss.item()


class ReLUActorNet(nn.Module):
    def __init__(self, input_shape, lr, critic_model, actfn=None):
        super().__init__()
        self.Nlayers = len(input_shape) - 1
        self.weights = []
        self.biases = []
        for layer in range(self.Nlayers):
            weights = (2 * np.sqrt(
                6 / (input_shape[layer] + input_shape[layer + 1])
            )) * (torch.rand((input_shape[layer], input_shape[layer + 1])) - 0.5)
            biases = torch.zeros(input_shape[layer + 1])
            weights.requires_grad = True
            biases.requires_grad = True
            self.weights.append(weights)
            self.biases.append(biases)
        self.optimiser = optim.Adam(
            self.weights + self.biases,
            lr=lr,
            weight_decay=1e-5,
        )
        self.actfn = nn.ReLU() if actfn is None else actfn
        self.critic_model = critic_model

    def forward(self, x):
        h = torch.matmul(x, self.weights[0]) + self.biases[0]
        activation = self.actfn(h)
        for layer in range(1, self.Nlayers):
            h = torch.matmul(activation, self.weights[layer]) + self.biases[layer]
            activation = self.actfn(h)
        return h

    def train(self, x):
        self.optimiser.zero_grad()
        action = self.forward(x)
        critic_input = torch.cat((action, x), dim=1)
        q_values = self.critic_model.forward(critic_input)
        loss = -q_values.mean()
        loss.backward()
        self.optimiser.step()
        return loss.item()


def state_normalisation(state):
    normalised_state = np.zeros_like(state)
    normalised_state[0] = state[0] / 2.4
    normalised_state[1] = state[1] / 3
    normalised_state[2] = state[2] / 0.418
    normalised_state[3] = state[3] / 5
    return normalised_state


def job_setting(job_index):
    return (
        NETWORK_WIDTHS[job_index % len(NETWORK_WIDTHS)],
        job_index // len(NETWORK_WIDTHS),
    )


def result_paths(job_index, output_dir):
    network_width, run = job_setting(job_index)
    suffix = (
        f'CartPole Continous, Activation={ACTIVATION_NAME}, '
        f'N={network_width}, Run={run}'
    )
    return (
        output_dir / f'MLP Actor Network, {suffix}.pt',
        output_dir / f'MLP Critic Network, {suffix}.pt',
        output_dir / f'MLP Trial Lengths, {suffix}.npy',
    )


def train_job(job_index, output_dir):
    network_width, _ = job_setting(job_index)
    output_dir.mkdir(parents=True, exist_ok=True)
    return train_run(network_width, result_paths(job_index, output_dir))


def train_run(network_width, paths, *, actor_lr=1e-5, critic_lr=1e-3, report_progress=False):
    env = CartpoleEnvironment()
    critic_network = ReLUCriticNet(
        [5, network_width, network_width, network_width, 1],
        critic_lr,
    )
    prediction_network = ReLUCriticNet(
        [5, network_width, network_width, network_width, 1],
        1e-3,
    )
    for layer in range(critic_network.Nlayers):
        prediction_network.weights[layer] = torch.clone(
            critic_network.weights[layer]
        )
        prediction_network.biases[layer] = torch.clone(
            critic_network.biases[layer]
        )
    actor_network = ReLUActorNet(
        [4, network_width, network_width, network_width, 1],
        actor_lr,
        critic_network,
    )

    replay_buffer = np.zeros((1, 10))
    trial_lengths = np.zeros(EPISODE_COUNT, dtype=np.int64)

    for episode in range(EPISODE_COUNT):
        if len(replay_buffer) > REPLAY_BUFFER_CAPACITY:
            replay_buffer = replay_buffer[-REPLAY_BUFFER_RETENTION:]

        x, xdot, theta, thetadot, upright = env.reset()
        state = np.array([x, xdot, theta, thetadot]).reshape(-1)
        actor_input = state_normalisation(state)[None, :]
        action = actor_network.forward(torch.from_numpy(actor_input).float())
        xnew, xdotnew, thetanew, thetadotnew, upright, reward = (
            env.step_environment(
                action.squeeze().detach().numpy(),
                x,
                xdot,
                theta,
                thetadot,
                upright,
            )
        )
        new_state = np.array([xnew, xdotnew, thetanew, thetadotnew]).reshape(-1)
        replay_buffer[0] = np.concatenate((
            [action.squeeze().detach().numpy()],
            state_normalisation(state),
            state_normalisation(new_state),
            [reward],
        ))
        state = new_state
        executed_steps = 1

        for step_index in range(1, MAX_EPISODE_STEPS):
            if not upright:
                break
            actor_input = state_normalisation(state)[None, :]
            action = actor_network.forward(torch.from_numpy(actor_input).float())
            xnew, xdotnew, thetanew, thetadotnew, upright, reward = (
                env.step_environment(
                    action.squeeze().detach().numpy(),
                    xnew,
                    xdotnew,
                    thetanew,
                    thetadotnew,
                    upright,
                )
            )
            new_state = np.array(
                [xnew, xdotnew, thetanew, thetadotnew]
            ).reshape(-1)
            executed_steps += 1
            replay_entry = np.concatenate((
                [action.squeeze().detach().numpy()],
                state_normalisation(state),
                state_normalisation(new_state),
                reward.reshape(-1),
            ))[None, :]
            replay_buffer = np.concatenate((replay_buffer, replay_entry), axis=0)

            sample_count = min(BATCH_SIZE, len(replay_buffer))
            sample_indices = np.random.randint(
                0,
                len(replay_buffer),
                sample_count,
            )
            current_inputs = torch.from_numpy(
                replay_buffer[sample_indices, :5]
            ).float()
            critic_network.forward(current_inputs)
            new_states = torch.from_numpy(
                replay_buffer[sample_indices, 5:9]
            ).float()
            new_action = actor_network.forward(new_states)
            target_inputs = torch.cat((new_action, new_states), dim=1)
            next_values = prediction_network.forward(target_inputs)
            targets = (
                torch.from_numpy(
                    replay_buffer[sample_indices, -1]
                ).unsqueeze(-1)
                + DISCOUNT_FACTOR * next_values
            ).float()
            critic_network.train(current_inputs, targets)
            with torch.no_grad():
                for layer in range(prediction_network.Nlayers):
                    prediction_network.biases[layer] = (
                        prediction_network.biases[layer]
                        * (1 - TARGET_UPDATE_RATE)
                        + TARGET_UPDATE_RATE * critic_network.biases[layer]
                    )
                    prediction_network.weights[layer] = (
                        prediction_network.weights[layer]
                        * (1 - TARGET_UPDATE_RATE)
                        + TARGET_UPDATE_RATE * critic_network.weights[layer]
                    )
            actor_network.train(current_inputs[:, 1:])
            state = new_state

        trial_lengths[episode] = executed_steps
        if report_progress and (episode + 1) % 100 == 0:
            mean = trial_lengths[episode - 99:episode + 1].mean()
            print(f'{episode + 1}/{EPISODE_COUNT} episodes, last 100 mean length {mean:.1f}', flush=True)

    save_ddpg_result(paths, actor_network, critic_network, trial_lengths)
    return actor_network, critic_network, trial_lengths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--job',
        type=int,
        choices=range(RUNS_PER_WIDTH * len(NETWORK_WIDTHS)),
        metavar='INDEX',
    )
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    torch.set_default_device('cpu')
    jobs = (
        range(RUNS_PER_WIDTH * len(NETWORK_WIDTHS))
        if args.job is None
        else (args.job,)
    )
    for job_index in jobs:
        train_job(job_index, args.output_dir)


if __name__ == '__main__':
    main()
