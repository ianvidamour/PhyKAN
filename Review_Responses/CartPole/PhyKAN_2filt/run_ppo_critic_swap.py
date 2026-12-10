"""Swap the PPO critics between the width-3 PhyKAN and width-8 Tanh MLP."""

import argparse
from pathlib import Path
import sys

import torch

import KAN_CartPole_continuous_PPO as ppo
from KAN_CartPole_continuous_PPO_MLP import PPO_MLP


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('actor', choices=('kan', 'mlp'))
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--steps', type=int, default=100_000)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()

    kan_actor, kan_critic = ppo.PhyKAN_actor, ppo.PhyKAN_critic
    if args.actor == 'kan':
        actor, control_critic, width = kan_actor, kan_critic, 3
        other_actor, other_critic, other_width = PPO_MLP, PPO_MLP, 8
        actor_options = ['--actor-init', 'orthogonal-steep', '--actor-init-gain', '1.3']
    else:
        actor, control_critic, width = PPO_MLP, PPO_MLP, 8
        other_actor, other_critic, other_width = kan_actor, kan_critic, 3
        actor_options = []

    def make_swapped_critic(shape, filters, low_vals, high_vals, lr):
        # Preserve the actor control's RNG sequence through initialisation.
        # In particular, the PhyKAN actor's orthogonal pass follows this call.
        control_critic(shape, filters, low_vals, high_vals, lr=lr)
        other_shape = [shape[0], other_width, other_width, other_width, shape[-1]]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(args.seed)
            other_actor(other_shape, filters, low_vals, high_vals, lr=lr)
            return other_critic(other_shape, filters, low_vals, high_vals, lr=lr)

    ppo.PhyKAN_actor = actor
    ppo.PhyKAN_critic = make_swapped_critic
    sys.argv = [
        sys.argv[0], '--width', str(width), '--seed', str(args.seed),
        '--steps', str(args.steps), '--eval-episodes', '20',
        '--output-dir', str(args.output_dir), *actor_options,
    ]
    ppo.main()


if __name__ == '__main__':
    main()
