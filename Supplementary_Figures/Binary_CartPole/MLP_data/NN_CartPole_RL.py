#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun  4 14:35:33 2025

@author: ian
"""

import torch.optim as optim
import gym
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
device = 'cpu'
torch.set_default_device(device)


class Net(nn.Module):
    def __init__(self, input_dim, hidden, output_dim):
        super(Net, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc23 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, output_dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.fc1(x)
        out = self.sigmoid(out)
        out = self.fc2(out)
        out = self.sigmoid(out)
        out = self.fc23(out)
        out = self.sigmoid(out)
        out = self.fc3(out)
        return out


def gen_samples(Xin, Yin, batch_size):
    indices = torch.randint(len(Xin), (batch_size,), device=device)
    Xsample = Xin[indices]
    Ysample = Yin[indices]
    return Xsample, Ysample


env = gym.make('CartPole-v1')
shape = [4, 50, 2]

gamma = 0.95
replay_buffer = np.zeros((1, 11))
state, info = env.reset()
terminated = False
tau = 0.5
epsilon = 0.33


def softmax(inputs, tau):
    t1 = np.exp(inputs[0, 0]/tau)
    t2 = np.exp(inputs[0, 1]/tau)
    out1 = t1/(t1+t2)
    out2 = t2/(t1+t2)
    return out1, out2


replay_buffer = np.zeros((1, 11))
trial_lengths = np.zeros((10, 1000))


def reward_shaping(state, reward):
    x, x_dot, theta, theta_dot = state
    r = np.copy(reward)
    p1 = np.abs(x)  # Penalise cart position, favouring centre
    # Penalise cart velocity, favouring lower velocities
    p2 = 0.1*np.abs(x_dot)
    p3 = np.abs(theta)  # Penalise pole angle, favouring close to zero
    # Penalise angular velocity, favouring low velocities
    p4 = 0.5*np.abs(theta_dot)
    shaped_reward = r - p1 - p2 - p3 - p4
    return shaped_reward

def state_normalisation(state):
    norm_state = np.zeros_like(state)
    norm_state[0] = state[0]/2.4 
    norm_state[1] = state[1]/3 
    norm_state[2] = state[2]/0.418 
    norm_state[3] = state[3]/5 
    return norm_state


update_tau = 0.001
lossfn = nn.MSELoss()
for N in [10, 20, 30, 40, 50, 75, 100, 150, 200]:
    update_tau = 0.001
    shape = [4, N, N, N, 2]
    for run in range(10):
        model = Net(4, N, 2)
        prediction_network = Net(4, N, 2)
        with torch.no_grad():
            for p in ['weight', 'bias']:
                prediction_network.fc1.state_dict(
                )[p] = model.fc1.state_dict()[p]
                prediction_network.fc2.state_dict(
                )[p] = model.fc2.state_dict()[p]
                prediction_network.fc23.state_dict(
                )[p] = model.fc23.state_dict()[p]
                prediction_network.fc3.state_dict(
                )[p] = model.fc3.state_dict()[p]
        optimiser = optim.Adam(model.parameters(), lr=1e-3)
        replay_buffer = np.zeros((1, 11))
        for episode in range(1000):
            action_list = []
            # Generate inputs from action and state
            inputs = np.zeros((1, 4))
            inputs[0, :] = state + np.random.standard_normal(state.shape)*0.05
            # Predict Q values
            output = model.forward(torch.from_numpy(inputs).float())
            # Select action based on epsilon greedy polic
            action = np.zeros(2)
            p1, p2 = softmax(output.detach().numpy(), tau)
            rand = np.random.ranf(1)
            if p1 > rand:
                action = np.array([1, 0])
            else:
                action = np.array([0, 1])
            action_list.append(np.argmax(action))
            # Step the agent
            new_state, reward, terminated, truncated, info = env.step(
                np.argmax(action))
            # Penalise based on pole angle and location
            shaped_reward = reward_shaping(new_state, reward)
            # Add details to replay buffer
            buffer_entry = np.concatenate(
                (action, state, new_state, [shaped_reward]))
            replay_buffer[0] = buffer_entry
            state = new_state
            for step in range(500):
                if terminated == False:
                    # Create inputs from state and action
                    inputs = np.zeros((1, 4))
                    inputs[0, :] = state
                    # Predict Q values
                    output = model.forward(torch.from_numpy(inputs).float())
                    # Select actions
                    action = np.zeros(2)
                    p1, p2 = softmax(output.detach().numpy(), tau)
                    rand = np.random.ranf(1)
                    if p1 > rand:
                        action = np.array([1, 0])
                    else:
                        action = np.array([0, 1])
                    action_list.append(np.argmax(action))
                    # Future step
                    new_state, reward, terminated, truncated, info = env.step(
                        np.argmax(action))
                    # Penalise based on pole angle and location
                    shaped_reward = reward_shaping(new_state, reward)
                    # Add to buffer
                    buffer_entry = np.concatenate(
                        (action, state, new_state, [shaped_reward]))[None, :]
                    replay_buffer = np.concatenate(
                        (replay_buffer, buffer_entry), axis=0)
                    # Target prediction for network training
                    ks = np.random.randint(
                        0, len(replay_buffer), np.min([50, len(replay_buffer)]))
                    # Use update network to predict current Q values
                    current_inputs = torch.from_numpy(replay_buffer[ks, 2:6]+0.005*np.random.standard_normal(replay_buffer[ks, 2:6].shape))
                    q_values = model.forward(current_inputs.float())
                    # Create table of actions
                    actions = replay_buffer[ks, :2]
                    selected_actions = np.argmax(actions, axis=1)
                    skipped_actions = np.argmin(actions, axis=1)
                    # Generate new inputs from model predictions
                    new_states = torch.from_numpy(replay_buffer[ks, 6:10])
                    # Use prediction network for future q values
                    new_q = prediction_network.forward(new_states.float())
                    targets = (torch.from_numpy(replay_buffer[ks, -1]).unsqueeze(-1) + gamma * torch.amax(
                        new_q, dim=1).unsqueeze(-1)).tile(1, 2).float()
                    # Mask unselected actions by setting the delta to zero
                    for i, j in enumerate(skipped_actions):
                        targets[i, j] = torch.clone(q_values[i, j])
                    optimiser.zero_grad()
                    pred = model.forward(current_inputs.float())
                    loss = lossfn(pred, targets.float())
                    loss.backward()
                    optimiser.step()
                    # Soft update for prediction network
                    with torch.no_grad():
                        for p in ['weight', 'bias']:
                            prediction_network.fc1.state_dict()[p] = (
                                1-update_tau)*prediction_network.fc1.state_dict()[p] + update_tau*model.fc1.state_dict()[p]
                            prediction_network.fc2.state_dict()[p] = (
                                1-update_tau)*prediction_network.fc2.state_dict()[p] + update_tau*model.fc2.state_dict()[p]
                            prediction_network.fc23.state_dict()[p] = (
                                1-update_tau)*prediction_network.fc23.state_dict()[p] + update_tau*model.fc23.state_dict()[p]
                            prediction_network.fc3.state_dict()[p] = (
                                1-update_tau)*prediction_network.fc3.state_dict()[p] + update_tau*model.fc3.state_dict()[p]
                    # Update state
                    state = new_state

                else:
                    if episode % 10 == 0:
                        print(action_list)
                        print(len(action_list))
                    state, info = env.reset()
                    break
            # Greedy run
            action_list = []
            state, info = env.reset()
            # Generate inputs from action and state
            inputs = np.zeros((1, 4))
            inputs[0] = state
            # Predict Q values
            output = model.forward(torch.from_numpy(inputs).float())
            # Select actions
            action = np.argmax(output.detach().numpy())
            action_list.append(action)
            # Future step
            new_state, reward, terminated, truncated, info = env.step(action)
            shaped_reward = reward_shaping(new_state, reward)
            state = new_state
            for step in range(500):
                if terminated == False:
                    # Generate inputs from action and state
                    inputs = np.zeros((1, 4))
                    inputs[0] = state
                    # Predict Q values
                    output = model.forward(torch.from_numpy(inputs).float())
                    # Select actions
                    action = np.argmax(output.detach().numpy())
                    action_list.append(action)
                    # Future step
                    new_state, reward, terminated, truncated, info = env.step(
                        action)
                    shaped_reward = reward_shaping(new_state, reward)
                    state = new_state
                else:
                    state, info = env.reset()
                    break
            trial_lengths[run, episode] = len(action_list)
            print(episode, len(action_list))

    np.save('Trial Lengths, CartPole Sigmoid MLP shape = ' +
            str(shape[:])+' run.npy', trial_lengths)
