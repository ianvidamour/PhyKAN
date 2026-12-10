#!/usr/bin/env python3
"""Train PPO with Tanh MLP actor and critic for the CartPole sweep."""

import sys

import torch
from torch import nn

import KAN_CartPole_continuous_PPO as ppo


class PPO_MLP(nn.Module):
    def __init__(self, shape, filters, low_vals, high_vals, lr):
        super().__init__()
        self.KANshape = list(shape)
        layers = []
        for input_size, output_size in zip(shape[:-2], shape[1:-1]):
            layers.extend((nn.Linear(input_size, output_size), nn.Tanh()))
        layers.append(nn.Linear(shape[-2], shape[-1]))
        self.net = nn.Sequential(*layers)
        for layer in self.net[::2]:
            nn.init.orthogonal_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.filter_params = list(self.parameters())
        self.filter_optim = torch.optim.Adam(self.filter_params, lr=lr)

    def forward(self, states):
        return [self.net(states)]


def mlp_parameter_count(width, input_size=4):
    """Count actor weights and biases for the matched three-hidden-layer MLP."""
    shape = [input_size, width, width, width, 1]
    model = PPO_MLP(shape, 0, None, None, lr=1e-3)
    return sum(parameter.numel() for parameter in model.filter_params)


def main():
    ppo.PhyKAN_actor = PPO_MLP
    ppo.PhyKAN_critic = PPO_MLP
    ppo.main()


if __name__ == '__main__':
    sys.exit(main())
