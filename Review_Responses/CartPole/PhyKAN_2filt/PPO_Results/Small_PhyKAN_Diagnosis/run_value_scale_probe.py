"""Probe critic scale and architecture for the width-2, one-layer PhyKAN actor."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import torch


TRAINER_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TRAINER_DIR))
import KAN_CartPole_continuous_PPO as ppo
from KAN_CartPole_continuous_PPO_MLP import PPO_MLP


WIDTH = 2
STEPS = 100_000
ACTOR_INIT_GAIN = 1.3
UNSCALED_VALUE_BOUND = WIDTH * ppo.FILTERS_PER_UNIT * 1.5
MLP_CRITIC_WIDTH = 10  # 61 parameters, compared with the PhyKAN critic's 60.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--value-scale', type=float, choices=(1, 16), required=True)
    parser.add_argument('--critic', choices=('kan', 'mlp'), default='kan')
    parser.add_argument('--output-gains', action='store_true')
    parser.add_argument('--output-dir', type=Path, required=True)
    options = parser.parse_args()
    options.output_dir.mkdir(parents=True, exist_ok=True)

    original_update = ppo.update_policy
    original_critic = ppo.PhyKAN_critic
    original_gain_critic = ppo.PhyKAN_output_gain_critic

    def make_mlp_critic(shape, filters, low, high, lr):
        # Match the RNG state of the original PhyKAN run before the actor's
        # orthogonal initialisation and first rollout.
        original_critic(shape, filters, low, high, lr=lr)
        mlp_shape = [shape[0], MLP_CRITIC_WIDTH, shape[-1]]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(options.seed)
            PPO_MLP(mlp_shape, filters, low, high, lr=lr)
            return PPO_MLP(mlp_shape, filters, low, high, lr=lr)

    evaluation_env = ppo.CartpoleEnvironment()
    steps = 0
    next_probe = 20_000
    with (options.output_dir / 'rollout_metrics.csv').open('w', newline='') as metrics_file:
        writer = csv.DictWriter(metrics_file, fieldnames=[
            'steps', 'action_std', 'pre_update_value_mean', 'post_update_target_rmse',
            'target_above_unscaled_bound_fraction', 'policy_kl', 'probe_mean_length',
            'probe_capped_episodes',
        ])
        writer.writeheader()

        def update(actor, critic, log_std, data, args):
            nonlocal steps, next_probe
            states, critic_states, _, offsets, _, old_means, old_std, advantages, returns = data
            original_update(actor, critic, log_std, data, args)
            steps += len(returns)
            with torch.no_grad():
                values = args.value_scale * critic(critic_states)[-1].squeeze(-1)
                old_policy = torch.distributions.Normal(old_means, old_std)
                new_policy = ppo.policy_distribution(actor, states, log_std, offsets)
                row = {
                    'steps': steps,
                    'action_std': new_policy.scale[0].item(),
                    'pre_update_value_mean': (returns - advantages).mean().item(),
                    'post_update_target_rmse': (values - returns).square().mean().sqrt().item(),
                    'target_above_unscaled_bound_fraction': (
                        returns > UNSCALED_VALUE_BOUND
                    ).float().mean().item(),
                    'policy_kl': torch.distributions.kl_divergence(old_policy, new_policy).mean().item(),
                }
            if steps >= next_probe:
                # Match the trainer's evaluation starts and preserve training RNG.
                random_state = np.random.get_state()
                np.random.seed(options.seed + 1)
                try:
                    lengths = ppo.evaluate_policy(evaluation_env, actor, 20)
                finally:
                    np.random.set_state(random_state)
                row['probe_mean_length'] = lengths.mean()
                row['probe_capped_episodes'] = (lengths == ppo.MAX_EPISODE_STEPS).sum()
                next_probe += 20_000
            writer.writerow(row)
            metrics_file.flush()

        ppo.update_policy = update
        if options.critic == 'mlp':
            if options.output_gains:
                ppo.PhyKAN_output_gain_critic = make_mlp_critic
            else:
                ppo.PhyKAN_critic = make_mlp_critic
        sys.argv = [
            sys.argv[0], '--width', str(WIDTH), '--hidden-layers', '1',
            '--steps', str(STEPS), '--seed', str(options.seed),
            '--actor-init', 'orthogonal-steep', '--actor-init-gain', str(ACTOR_INIT_GAIN),
            '--value-scale', str(options.value_scale), '--output-dir', str(options.output_dir),
        ]
        if options.output_gains:
            sys.argv.append('--output-gains')
        try:
            ppo.main()
        finally:
            ppo.update_policy = original_update
            ppo.PhyKAN_critic = original_critic
            ppo.PhyKAN_output_gain_critic = original_gain_critic


if __name__ == '__main__':
    main()
