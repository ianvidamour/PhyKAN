#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul 29 17:01:33 2026

@author: ian
"""
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from pv_support import (
    KAN_NETWORK_WIDTHS,
    evaluate_actor_power,
    add_experience,
    find_power_curve,
    reward_interpolation,
    state_normalisation,
    step_agent as shared_step_agent,
    step_power,
)
device='cpu'
torch.set_default_device(device)

return_reward = reward_interpolation

def step_agent(state, actor_model, power_data, current_data, ratio):
    return shared_step_agent(
        state,
        actor_model,
        power_data,
        current_data,
        ratio,
        reward_interpolation,
        clip_voltage=False,
        scalar_action=False,
    )


def sig(x):
    return 1/(1+np.exp(-x/0.5))
    
class Experimental_interpolation_model():
    def __init__(self, edge_responses, edge_mask, sigmoid_s=0.5):
        self.Nlayers = len(edge_responses)
        self.edge_mask = []
        for layer in edge_mask:
            self.edge_mask.append(layer.numpy())
        self.edge_responses = edge_responses
        self.N_disc = len(edge_responses[0][0,0])-1
        self.sigmoid_s = sigmoid_s
        
    def linear_interpolate(self, edge_response, input_data):
        discsteps = self.N_disc
        steps = np.asarray(np.floor((input_data*discsteps)), dtype='int')
        if steps>=discsteps:
            return edge_response[discsteps]
        else:
            remainder = discsteps*(input_data - (steps/discsteps))
            lows = edge_response[steps]
            highs = edge_response[steps + 1]
            difference = highs - lows
            interpolate = lows+difference*remainder
            return interpolate
        
    def forward(self, input_data):
        batch_size = input_data.shape[0]
        # Initialise inputs to and outputs from each layer
        inputs = []
        outputs = []
        for i in range(self.Nlayers):
            inputs.append(np.zeros((batch_size, self.edge_responses[i].shape[0])))
            outputs.append(np.zeros((batch_size, self.edge_responses[i].shape[1])))
        inputs[0] = self.sig(input_data)
        # Pass through model
        for layer in range(self.Nlayers):
            shape = [self.edge_responses[layer].shape[0], self.edge_responses[layer].shape[1]]
            for pre in range(shape[0]):
                for post in range(shape[1]):
                    outputs[layer][:, post] += self.linear_interpolate(self.edge_responses[layer][pre, post], inputs[layer][:, pre])*self.edge_mask[layer][pre, post]
            if layer < self.Nlayers-1:
                inputs[layer+1][:, :] = self.sig(outputs[layer][:, :])
        return outputs

    def sig(self, x):
        return 1/(1+np.exp(-x/self.sigmoid_s))

    
def linear_interpolate(edge_response, input_data, discsteps=7022):
    steps = np.asarray(np.floor((input_data*discsteps)), dtype='int')
    remainder = discsteps*(input_data - (steps/discsteps))
    lows = edge_response[steps]
    highs = edge_response[steps + 1]
    difference = highs - lows
    interpolate = lows+difference*remainder
    return interpolate

def signif(x, p):
    x = np.asarray(x)
    x_positive = np.where(np.isfinite(x) & (x != 0), np.abs(x), 10**(p-1))
    mags = 10 ** (p - 1 - np.floor(np.log10(x_positive)))
    return np.round(x * mags) / mags

def evaluate_saved_filters(script_dir, show=True):
    torch.set_default_device('cpu')
    power_data = np.load(script_dir / 'power_data.npy')
    current_data = np.load(script_dir / 'current_data.npy')
    performance = np.zeros((len(KAN_NETWORK_WIDTHS), 10))

    for width_index, network_width in enumerate(KAN_NETWORK_WIDTHS):
        for run in range(10):
            np.random.seed(run)
            edge_path = (
                script_dir
                / 'PV_Transfer'
                / f'PV Control Scaled Filters, N {network_width} Run {run}.npy'
            )
            model_path = (
                script_dir
                / 'HPC_Data'
                / 'Control'
                / 'Matched_Penalty'
                / 'KANs'
                / '1L_6filt'
                / f'Actor network, PV Control, Matched_Penalty, N={network_width}, run {run}.pt'
            )
            edge_responses = np.load(edge_path, allow_pickle=True)
            model = torch.load(
                model_path,
                weights_only=False,
                map_location='cpu',
            )
            experimental_model = Experimental_interpolation_model(
                edge_responses,
                model.edge_mask,
            )
            performance[width_index, run] = evaluate_actor_power(
                experimental_model,
                power_data,
                current_data,
                reward_interpolation,
                clip_voltage=False,
                scalar_action=False,
            )
            print(performance[width_index, run])

    np.save(script_dir / 'PV_Experimental_KAN_scores.npy', performance)
    if show:
        plt.figure()
        plt.title('Experiment')
        plt.plot(KAN_NETWORK_WIDTHS, performance.mean(axis=1))
        plt.fill_between(
            KAN_NETWORK_WIDTHS,
            performance.mean(axis=1) - performance.std(axis=1),
            performance.mean(axis=1) + performance.std(axis=1),
            alpha=0.2,
        )
        plt.show()
    return performance


if __name__ == '__main__':
    evaluate_saved_filters(Path(__file__).resolve().parent)