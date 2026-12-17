#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun  4 14:35:33 2025

@author: ian
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pv_support import (
    MLP_NETWORK_WIDTHS,
    add_experience,
    find_power_curve,
    job_setting,
    reward_mlp_matched_penalty_training,
    reward_mlp_training,
    state_normalisation,
    step_agent as shared_step_agent,
    step_power,
)

torch.set_default_tensor_type(torch.DoubleTensor)


class CriticNet(nn.Module):
    def __init__(self, input_shape, lr, actfn=nn.Sigmoid(), lossfn=nn.MSELoss()):
        super().__init__()
        self.Nlayers = len(input_shape) - 1
        self.weights = []
        self.biases = []
        for layer in range(self.Nlayers):
            weights = (2 * np.sqrt(6 / (input_shape[layer] + input_shape[layer + 1]))) * (
                torch.rand((input_shape[layer], input_shape[layer + 1])) - 0.5
            )
            biases = torch.zeros((input_shape[layer + 1]))
            weights.requires_grad = True
            biases.requires_grad = True
            self.weights.append(weights)
            self.biases.append(biases)
        self.optimiser = optim.Adam(self.weights + self.biases, lr=lr)
        self.actfn = actfn
        self.lossfn = lossfn

    def forward(self, x):
        h = torch.matmul(x, self.weights[0]) + self.biases[0]
        activation = self.actfn(h)
        for i in range(1, self.Nlayers):
            h = torch.matmul(activation, self.weights[i]) + self.biases[i]
            activation = self.actfn(h)
        return h

    def train(self, x, y):
        self.optimiser.zero_grad()
        ypred = self.forward(x)
        loss = self.lossfn(ypred, y)
        loss.backward()
        self.optimiser.step()
        return loss.item()


class ActorNet(nn.Module):
    def __init__(self, input_shape, lr, critic_model, actfn=nn.Sigmoid()):
        super().__init__()
        self.Nlayers = len(input_shape) - 1
        self.weights = []
        self.biases = []
        for layer in range(self.Nlayers):
            weights = (2 * np.sqrt(6 / (input_shape[layer] + input_shape[layer + 1]))) * (
                torch.rand((input_shape[layer], input_shape[layer + 1])) - 0.5
            )
            biases = torch.zeros((input_shape[layer + 1]))
            weights.requires_grad = True
            biases.requires_grad = True
            self.weights.append(weights)
            self.biases.append(biases)
        self.optimiser = optim.Adam(self.weights + self.biases, lr=lr, weight_decay=1e-5)
        self.actfn = actfn
        self.critic_model = critic_model

    def forward(self, x):
        h = torch.matmul(x, self.weights[0]) + self.biases[0]
        activation = self.actfn(h)
        for i in range(1, self.Nlayers):
            h = torch.matmul(activation, self.weights[i]) + self.biases[i]
            activation = self.actfn(h)
        return h

    def train(self, x):
        self.optimiser.zero_grad()
        action = self.forward(x)
        critic_in = torch.cat((action, x), dim=1)
        q_values = self.critic_model.forward(critic_in)
        loss = -1 * q_values.mean() + 1e-4 * action.abs().mean()
        loss.backward()
        self.optimiser.step()
        return loss.item()


return_reward = reward_mlp_training


def step_agent(state, actor_model, power_data, current_data, ratio):
    return shared_step_agent(
        state,
        actor_model,
        power_data,
        current_data,
        ratio,
        return_reward,
        clip_voltage=True,
        scalar_action=True,
    )


def training_step(model, prediction_network, replay_buffer, Nactions, Nstates, batch_size=50):
    ks = np.random.randint(0, len(replay_buffer), np.min([batch_size, len(replay_buffer)]))
    ks = np.concatenate(([-1], ks))
    current_inputs = torch.from_numpy(replay_buffer[ks, Nactions:Nactions + Nstates])
    activations = model.forward(current_inputs)
    q_values = activations
    actions = replay_buffer[ks, :Nactions]
    selected_actions = np.argmax(actions, axis=1)
    mask = np.zeros_like(actions)
    for ind in range(len(mask)):
        mask[ind, selected_actions[ind]] = 1
    skipped_actions = np.where(mask == 0)
    new_states = torch.from_numpy(replay_buffer[ks, Nactions + Nstates:Nactions + 2 * Nstates])
    new_q = prediction_network.forward(new_states)[-1]
    targets = (
        torch.from_numpy(replay_buffer[ks, -1]).unsqueeze(-1) + gamma * torch.amax(new_q, dim=1).unsqueeze(-1)
    ).tile(1, Nactions).double()
    targets[skipped_actions[0], skipped_actions[1]] = torch.clone(q_values[skipped_actions[0], skipped_actions[1]])
    loss, rawloss, stabloss = model.train(current_inputs.double(), targets.double(), penalty=True, lamda=1e-4)
    with torch.no_grad():
        for l in range(prediction_network.Nlayers):
            prediction_network.filter_params[l] = (
                prediction_network.filter_params[l] * (1 - update_tau) + update_tau * model.filter_params[l]
            )
    return loss, activations, current_inputs


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('job', type=int)
    parser.add_argument(
        '--matched-penalty',
        action='store_true',
        help='use the -1 voltage-boundary penalty matched to the PhyKAN baseline',
    )
    args = parser.parse_args()
    if args.matched_penalty:
        return_reward = reward_mlp_matched_penalty_training

    device = 'cpu'
    try:
        torch.set_default_device(device)
    except AttributeError:
        pass

    script_dir = Path(__file__).resolve().parent
    low_vals = np.load(script_dir / 'LowFilterVals.npy')
    high_vals = np.load(script_dir / 'HighFilterVals.npy')

    state_data = np.load(script_dir / 'state_data.npy')
    power_data = np.load(script_dir / 'power_data.npy')
    current_data = np.load(script_dir / 'current_data.npy')

    network_width, run = job_setting(args.job, MLP_NETWORK_WIDTHS)
    penalty_marker = ', Matched_Penalty' if args.matched_penalty else ''
    results_dir = script_dir / 'HPC_Data' / 'Control'
    results_dir = results_dir / ('Matched_Penalty' if args.matched_penalty else 'Original_Penalty')
    results_dir = results_dir / 'MLPs' / '2L'
    actor_path = (
        results_dir / f'MLP Actor network 2L, PV Control{penalty_marker}, '
        f'N={network_width}, run {run}.pt'
    )
    if Path(actor_path).is_file():
        print('Run completed successfully')
        raise SystemExit(0)
    update_tau = 0.001
    gamma = 0.95
    critic_network = CriticNet([5, network_width, network_width, 1], 1e-3)
    prediction_network = CriticNet([5, network_width, network_width, 1], 1e-3)
    for l in range(critic_network.Nlayers):
        prediction_network.weights[l] = torch.clone(critic_network.weights[l])
        prediction_network.biases[l] = torch.clone(critic_network.biases[l])
    actor_network = ActorNet([4, network_width, network_width, 1], 1e-4, critic_network)

    gamma = 0.75
    tau = 1
    epsilon = 0.33
    Nactions = 1
    Nstate = 4
    replay_buffer = np.zeros((1, Nactions + Nstate * 2 + 1))

    N_episodes = 2000
    T = 1000
    Rs = np.zeros([N_episodes, T])
    update_tau = 0.001

    for episode in range(2000):
        if len(replay_buffer) > 100000:
            replay_buffer = replay_buffer[-10000:]
        power_plot = np.zeros((50))
        V_plot = np.zeros((50))
        k = int(np.random.randint(0, 2000))
        start_V = float(np.random.ranf() * 200.0)
        power, current, ratio = find_power_curve(power_data[k], current_data[k], start_V)
        state = np.array([start_V, current, 0.0, ratio], dtype=float)
        action_list = []
        new_state, action, reward, new_ratio, power = step_agent(state, actor_network, power_data[k], current_data[k], ratio)
        buffer_entry = np.concatenate(
            (action, state_normalisation(state), state_normalisation(new_state), np.array([reward], dtype=float))
        )
        replay_buffer[0] = buffer_entry
        state = new_state
        ratio = new_ratio
        Rs[episode, 0] = reward
        for step in range(50):
            power_plot[step] = power
            V_plot[step] = new_state[0]
            inputs = np.zeros((1, 4), dtype=float)
            inputs[0, :] = state_normalisation(state)
            new_state, action, reward, new_ratio, power = step_agent(state, actor_network, power_data[k], current_data[k], ratio)
            buffer_entry = np.concatenate(
                (action, state_normalisation(state), state_normalisation(new_state), np.array([reward], dtype=float))
            )[None, :]
            replay_buffer = np.concatenate((replay_buffer, buffer_entry), axis=0)
            ks = np.random.randint(0, len(replay_buffer), np.min([50, len(replay_buffer)]))
            ks = np.concatenate(([-1], ks))
            current_inputs = torch.from_numpy(replay_buffer[ks, :Nactions + Nstate])
            q_values = critic_network.forward(current_inputs)
            actions = replay_buffer[ks, :Nactions]
            with torch.no_grad():
                new_states = torch.from_numpy(replay_buffer[ks, Nactions + Nstate:Nactions + Nstate * 2])
                new_actions = actor_network(new_states)
                new_inputs = torch.cat((new_actions, new_states), dim=1)
                new_q = prediction_network.forward(new_inputs)
                targets = (torch.from_numpy(replay_buffer[ks, -1]).unsqueeze(-1) + gamma * new_q).double()
            critic_network.train(current_inputs, targets)
            with torch.no_grad():
                for l in range(prediction_network.Nlayers):
                    prediction_network.biases[l] = prediction_network.biases[l] * (1 - update_tau) + update_tau * critic_network.biases[l]
                    prediction_network.weights[l] = prediction_network.weights[l] * (1 - update_tau) + update_tau * critic_network.weights[l]
            actor_network.train(current_inputs[:, 1:])
            state = new_state
            ratio = new_ratio
            Rs[episode, step] = reward
        print(episode, Rs[episode].sum())
        actor_network.critic_model = critic_network

    results_dir.mkdir(parents=True, exist_ok=True)
    torch.save(actor_network, actor_path)
    torch.save(
        critic_network,
        results_dir / f'MLP Critic network 2L, PV Control{penalty_marker}, N={network_width}, run {run}.pt',
    )
    torch.save(
        prediction_network,
        results_dir / f'MLP Prediction network 2L, PV Control{penalty_marker}, N={network_width}, run {run}.pt',
    )

    
    
    
