#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun  4 14:35:33 2025

@author: ian
"""

import sys
from pathlib import Path

import numpy as np
import torch
from CartPole_env import CartpoleEnvironment
from cartpole_support import save_ddpg_result
from PhyKAN_Util_actorcritic import PhyKAN_actor, PhyKAN_critic

Ns = [5, 6, 7, 8, 9, 10, 15, 20, 25, 30]
N_episodes = 1000


def state_normalisation(state):
    norm_state = np.zeros_like(state)
    norm_state[0] = state[0]/2.4 
    norm_state[1] = state[1]/3 
    norm_state[2] = state[2]/0.418 
    norm_state[3] = state[3]/5 
    return norm_state


def train_run(N, paths, *, actor_lr=1e-3, critic_lr=1e-2, report_progress=False):
    device='cpu'
    torch.set_default_device(device)

    source_dir = Path(__file__).resolve().parent
    low_vals = np.load(source_dir / 'LowFilterVals.npy')
    high_vals = np.load(source_dir / 'HighFilterVals.npy')

    env = CartpoleEnvironment()
    x, xdot, theta, thetadot, upright = env.reset()

    # Define shapes for each network
    actor_shape = [4, N, N, 1]
    critic_shape = [5, N, N, 1]

    # Initialise networks
    critic_model = PhyKAN_critic(critic_shape, 6, low_vals, high_vals, lr=critic_lr)
    actor_model = PhyKAN_actor(actor_shape, 6, low_vals, high_vals, load_model=critic_model, lr=actor_lr)
    prediction_network = PhyKAN_critic(critic_shape, 6, low_vals, high_vals, lr=1e-2)
    for l in range(critic_model.Nlayers):
        prediction_network.filter_params[l] = torch.clone(critic_model.filter_params[l])

    # Discount factor
    gamma = 0.95
    # Initialise buffer
    replay_buffer = np.zeros((1, 10))
    # Define rate of updating prediction network
    update_tau = 0.001

    # Store episode length
    trial_length = np.zeros(N_episodes)

    for episode in range(N_episodes):
        # First in, first out for replay buffer when exceeding a given length
        if len(replay_buffer)>100000:
            replay_buffer = replay_buffer[-10000:]
        # initialise environment and create state vector
        x, xdot, theta, thetadot, upright = env.reset()
        state = np.array([x, xdot, theta, thetadot]).flatten()
        # Generate inputs from state and scale
        inputs = np.zeros((1, 4))
        inputs[0, :] = state_normalisation(state)
        # Predict action from policy network
        action = actor_model.forward(torch.from_numpy(inputs))[-1]
        # Step the agent
        xnew, xdotnew, thetanew, thetadotnew, upright, reward = env.step_environment(action.squeeze().detach().numpy(), x, xdot, theta, thetadot, upright)
        new_state = np.array([xnew, xdotnew, thetanew, thetadotnew]).flatten()
        # Add details to replay buffer
        buffer_entry = np.concatenate(([action.squeeze().detach().numpy()], state_normalisation(state), state_normalisation(new_state), [reward]))
        replay_buffer[0] = buffer_entry
        # update state
        state = new_state
        for step in range(500):
            # While pole remains upright (in previous step)
            if upright == True:
                # Generate inputs from action and state
                inputs = np.zeros((1, 4))
                inputs[0, :] = state_normalisation(state)#+np.random.ranf(state.shape)*0.05
                # Predict Q values
                action = actor_model.forward(torch.from_numpy(inputs))[-1]
                # Step the agent
                xnew, xdotnew, thetanew, thetadotnew, upright, reward = env.step_environment(action.detach().numpy(), xnew, xdotnew, thetanew, thetadotnew, upright)
                new_state = np.array([xnew, xdotnew, thetanew, thetadotnew]).flatten()
                # Add details to replay buffer
                buffer_entry = np.concatenate(([action.squeeze().detach().numpy()], state_normalisation(state), state_normalisation(new_state), reward.flatten()))[None, :]
                replay_buffer = np.concatenate((replay_buffer, buffer_entry), axis=0)
                # Target prediction for network training
                ks = np.random.randint(0, len(replay_buffer), np.min([50, len(replay_buffer)]))
                # Use update network to predict current Q values
                current_inputs = torch.from_numpy(replay_buffer[ks, :5])
                q_values = critic_model.forward(current_inputs)[-1]
                # Generate new inputs from model predictions
                new_states = torch.from_numpy(replay_buffer[ks, 5:9])
                new_action = actor_model.forward(new_states)[-1]
                new_q_in = torch.cat((new_action, new_states), dim=1)
                # Use prediction network for future q values
                new_q = prediction_network.forward(new_q_in)[-1]
                targets = (torch.from_numpy(replay_buffer[ks, -1]).unsqueeze(-1) + gamma * new_q).float()
                # Step critic model
                loss, rawloss, stabloss = critic_model.train(current_inputs.float(), targets.float(), penalty=True, lamda=1e-4)
                # Soft update for prediction network
                with torch.no_grad():
                    for l in range(prediction_network.Nlayers):
                        prediction_network.filter_params[l] = prediction_network.filter_params[l] * (1-update_tau) + update_tau*critic_model.filter_params[l]
                # step actor model
                actor_model.train_actor_critic(current_inputs[:, 1:])
                # Update state
                state = new_state
            else:
                break
        trial_length[episode] = step
        if report_progress and (episode + 1) % 100 == 0:
            mean = trial_length[episode - 99:episode + 1].mean()
            print(f'{episode + 1}/{N_episodes} episodes, last 100 mean length {mean:.1f}', flush=True)
    save_ddpg_result(paths, actor_model, critic_model, trial_length)


def main():
    inp = int(sys.argv[1])
    N = Ns[inp % len(Ns)]
    run = inp // len(Ns)
    suffix = f'CartPole Continous, N={N}, Run={run}'
    paths = (
        Path(f'Actor Network, {suffix}.pt'),
        Path(f'Critic Network, {suffix}.pt'),
        Path(f'Trial Lengths, {suffix}.npy'),
    )
    train_run(N, paths)


if __name__ == '__main__':
    main()
