"""Run a controlled PhyKAN/MLP PPO ablation."""
import argparse
import sys
from pathlib import Path

import torch
from torch import nn

import KAN_CartPole_continuous_PPO as ppo


class MLP(nn.Module):
    def __init__(self, shape, filters, low_vals, high_vals, lr):
        super().__init__()
        self.KANshape = shape
        self.net = nn.Sequential(
            nn.Linear(shape[0], 35), nn.Tanh(),
            nn.Linear(35, 35), nn.Tanh(), nn.Linear(35, 1),
        )
        for layer in self.net[::2]:
            nn.init.orthogonal_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.filter_params = list(self.parameters())
        self.filter_optim = torch.optim.Adam(self.filter_params, lr=lr)

    def forward(self, states):
        return [self.net(states)]


class StrongerGainActor(ppo.PhyKAN_actor):
    gain_multiplier = 3
    center_at_zero = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        state = torch.zeros(1, self.KANshape[0])
        with torch.no_grad():
            original = super().forward(state)[-1]
            for parameters in self.filter_params:
                parameters[..., 0].mul_(self.gain_multiplier)
            target = torch.zeros_like(original) if self.center_at_zero else original
            self.initial_center_offset = target - super().forward(state)[-1]

    def forward(self, states, discrete=False):
        layers = super().forward(states, discrete=discrete)
        layers[-1] = layers[-1] + self.initial_center_offset
        return layers


class CenteredActor(StrongerGainActor):
    gain_multiplier = 1
    center_at_zero = True


class BalancedGainActor(ppo.PhyKAN_actor):
    """Strengthen initial gains and preserve the original action at zero input."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        state = torch.zeros(1, self.KANshape[0])
        final = self.filter_params[-1]
        with torch.no_grad():
            target = self(state)[-1].item()
            for parameters in self.filter_params:
                parameters[..., 0].mul_(3)
        output = self(state)[-1].squeeze()
        gradient, = torch.autograd.grad(output, final)
        with torch.no_grad():
            probability = self.sig(final[..., 0])
            gain = 3.0 * (probability - 0.5)
            derivative = (3.0 / self.sigmoid_s) * probability * (1.0 - probability)
            response = gradient[..., 0] / derivative
            # The output is linear in these effective gains for a fixed input.
            gain += (target - output) * response / response.square().sum()
            if torch.any(gain.abs() >= 1.5):
                raise ValueError('Balanced initial gains exceed the physical gain range')
            final[..., 0].copy_(self.sigmoid_s * torch.logit(0.5 + gain / 3.0))
            torch.testing.assert_close(self(state)[-1].squeeze(), torch.tensor(target), atol=1e-6, rtol=0)


def fixed_initialisation(cls, seed, role):
    def make(*args, **kwargs):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = cls(*args, **kwargs)
        parameters = sum(p.numel() for p in model.filter_params)
        state = torch.zeros((1, model.KANshape[0]), requires_grad=True)
        output = model(state)[-1].squeeze()
        slope, = torch.autograd.grad(output, state)
        print(f'{role}: {cls.__name__}, {parameters} weights, value at zero {output.item():.8f}, '
              f'input slope norm {slope.norm().item():.8f}, vector {slope.flatten().tolist()}', flush=True)
        if isinstance(model, StrongerGainActor):
            print(f'Fixed actor mean offset: {model.initial_center_offset.item():.12g}', flush=True)
        return model
    return make


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('actor', choices=['kan', 'mlp', 'stronger', 'centered', 'balanced'])
    parser.add_argument('critic', choices=['kan', 'mlp'])
    parser.add_argument('destination', type=Path)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--steps', type=int, default=100_000)
    options = parser.parse_args()
    actors = {
        'kan': ppo.PhyKAN_actor, 'mlp': MLP, 'stronger': StrongerGainActor,
        'centered': CenteredActor, 'balanced': BalancedGainActor,
    }
    critics = {'kan': ppo.PhyKAN_critic, 'mlp': MLP}
    ppo.PhyKAN_actor = fixed_initialisation(actors[options.actor], options.seed, 'Actor')
    ppo.PhyKAN_critic = fixed_initialisation(critics[options.critic], 10_000 + options.seed, 'Critic')
    sys.argv = [
        'ppo', '--width', '10', '--seed', str(options.seed), '--steps', str(options.steps),
        '--output-dir', str(options.destination),
    ]
    ppo.main()


if __name__ == '__main__':
    main()
