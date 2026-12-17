#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec 16 11:58:51 2025

@author: ian
"""

import numpy as np
import matplotlib.pyplot as plt
import argparse
import torch
from pathlib import Path

from PhyKAN_Util_actorcritic import *
from pv_support import (
    MLP_NETWORK_WIDTHS,
    evaluate_actor_power,
    find_power_curve,
    reward_mlp_evaluation,
    state_normalisation,
    step_agent as shared_step_agent,
    step_power,
)

class CriticNet(nn.Module):
    def __init__(self, input_shape, lr, actfn = nn.ReLU(), lossfn = nn.MSELoss()):
        super().__init__()
        self.Nlayers = len(input_shape)-1
        self.weights = []
        self.biases = []
        for layer in range(self.Nlayers):
            # Xavier initialisation for weights
            weights = (2*np.sqrt(6/(input_shape[layer]+input_shape[layer+1])))*(torch.rand((input_shape[layer], input_shape[layer+1]))-0.5)
            biases = torch.zeros((input_shape[layer+1]))
            weights.requires_grad=True
            biases.requires_grad=True
            self.weights.append(weights)
            self.biases.append(biases)
        self.optimiser = optim.Adam(self.weights+self.biases, lr=lr)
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
    
# Policy network for predicting what action to take with custom training routine
class ActorNet(nn.Module):
    def __init__(self, input_shape, lr, critic_model, actfn=nn.ReLU()):
        super().__init__()
        self.Nlayers = len(input_shape)-1
        self.weights = []
        self.biases = []
        for layer in range(self.Nlayers):
            # Xavier initialisation for weights
            weights = (2*np.sqrt(6/(input_shape[layer]+input_shape[layer+1])))*(torch.rand((input_shape[layer], input_shape[layer+1]))-0.5)
            biases = torch.zeros((input_shape[layer+1]))
            weights.requires_grad=True
            biases.requires_grad=True
            self.weights.append(weights)
            self.biases.append(biases)
        self.optimiser = optim.Adam(self.weights+self.biases, lr=lr, weight_decay=1e-5)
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
        loss = -1*q_values.mean() + 1e-4*action.abs().mean()
        loss.backward()
        self.optimiser.step()
        return loss.item()
    
return_reward = reward_mlp_evaluation

def step_agent(state, actor_model, power_data, current_data, ratio):
    return shared_step_agent(
        state,
        actor_model,
        power_data,
        current_data,
        ratio,
        reward_mlp_evaluation,
        clip_voltage=False,
        scalar_action=False,
    )




def evaluate_saved_runs(script_dir, show=True, matched_penalty=False):
    torch.set_default_device('cpu')
    power_data = np.load(script_dir / 'power_data.npy')
    current_data = np.load(script_dir / 'current_data.npy')
    performance = np.zeros((len(MLP_NETWORK_WIDTHS), 10))

    for width_index, network_width in enumerate(MLP_NETWORK_WIDTHS):
        for run in range(10):
            np.random.seed(run)
            if matched_penalty:
                actor_path = (
                    script_dir
                    / 'HPC_Data'
                    / 'Control'
                    / 'Matched_Penalty'
                    / 'MLPs'
                    / '2L'
                    / (
                        'MLP Actor network 2L, PV Control, Matched_Penalty, '
                        f'N={network_width}, run {run}.pt'
                    )
                )
            else:
                actor_path = (
                    script_dir
                    / 'HPC_Data'
                    / 'Control'
                    / 'Original_Penalty'
                    / 'MLPs'
                    / '2L'
                    / f'MLP Actor network 2L, PV Control, N={network_width}, run {run}.pt'
                )
            actor_network = torch.load(
                actor_path,
                weights_only=False,
            )
            performance[width_index, run] = evaluate_actor_power(
                actor_network,
                power_data,
                current_data,
                reward_mlp_evaluation,
                clip_voltage=False,
                scalar_action=False,
            )
            print(performance[width_index, run])

    score_filename = (
        'PV_MLP_Matched_Penalty_scores.npy'
        if matched_penalty
        else 'PV_MLP_scores.npy'
    )
    np.save(script_dir / score_filename, performance)
    if show:
        plt.figure()
        plt.plot(MLP_NETWORK_WIDTHS, performance.mean(axis=1))
        plt.fill_between(
            MLP_NETWORK_WIDTHS,
            performance.mean(axis=1) - performance.std(axis=1),
            performance.mean(axis=1) + performance.std(axis=1),
            alpha=0.2,
        )
        plt.show()
    return performance


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--matched-penalty', action='store_true')
    args = parser.parse_args()
    evaluate_saved_runs(
        Path(__file__).resolve().parent,
        matched_penalty=args.matched_penalty,
    )
