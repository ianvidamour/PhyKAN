"""Train width-3 PhyKAN PPO and record critic and advantage diagnostics."""

import argparse
import csv
from math import exp, log
from pathlib import Path
import sys

import numpy as np
import torch

import KAN_CartPole_continuous_PPO as ppo
from diagnose_ppo_critic import KAN_OUTPUT_BOUND, KAN_WIDTH, normalised_batch, rollout


PROBE_INTERVAL = 10_000
PROBE_STATE_COUNT = 32
PROBE_REPEATS = 16


@torch.no_grad()
def probe_values(actor, critic, log_std, scale, starts, env):
    """Compare value predictions with independent returns under the current noisy actor."""
    action_std = log_std.clamp(-5.0, 1.0).exp().item()
    repeated_starts = np.repeat(starts, PROBE_REPEATS, axis=0)
    returns = rollout(env, actor, repeated_starts, action_std, np.random.default_rng(2028))
    returns = returns.reshape(len(starts), PROBE_REPEATS)
    target = returns.mean(axis=1)
    values = scale * critic(normalised_batch(starts))[-1].squeeze(-1).numpy()
    errors = values - target
    return {
        'action_std': action_std,
        'value_mean': values.mean(),
        'return_mean': target.mean(),
        'value_rmse': np.sqrt(np.mean(errors ** 2)),
        'value_bias': errors.mean(),
        'mean_sampling_se': returns.std(axis=1, ddof=1).mean() / np.sqrt(PROBE_REPEATS),
        'return_above_unscaled_bound_fraction': (target > KAN_OUTPUT_BOUND).mean(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--value-scale', type=float, choices=(1, 16), required=True)
    parser.add_argument('--critic-lr', type=float, help='Critic learning rate (default: 0.001)')
    parser.add_argument('--initial-action-std', type=float,
                        help='Initial pre-tanh action standard deviation (default: 0.6)')
    parser.add_argument('--actor-init-sensitivity', '--actor-init-gain', type=float, default=1.3,
                        help='Requested orthogonal-steep layer sensitivity (default: 1.3)')
    parser.add_argument('--steps', type=int, default=100_000)
    parser.add_argument('--output-dir', type=Path, required=True)
    options = parser.parse_args()
    if options.critic_lr is not None and not 0 < options.critic_lr < float('inf'):
        parser.error('critic learning rate must be finite and positive')
    if options.initial_action_std is not None and not exp(-5) <= options.initial_action_std <= exp(1):
        parser.error('initial action standard deviation must be between exp(-5) and exp(1)')
    if not 0 < options.actor_init_sensitivity < float('inf'):
        parser.error('initial layer sensitivity must be finite and positive')

    # Match the environment's standard reset distribution on a separate RNG stream.
    starts = np.random.default_rng(2027).uniform(-0.05, 0.05, (PROBE_STATE_COUNT, 4))
    probe_env = ppo.CartpoleEnvironment()
    original_update = ppo.update_policy
    original_log_std = ppo.INITIAL_ACTION_LOG_STD
    options.output_dir.mkdir(parents=True, exist_ok=True)
    steps = 0
    next_probe = PROBE_INTERVAL

    with (options.output_dir / 'rollout_metrics.csv').open('w', newline='') as metrics_file, (
        options.output_dir / 'value_probes.csv'
    ).open('w', newline='') as probe_file:
        metrics_writer = csv.DictWriter(metrics_file, fieldnames=[
            'steps', 'action_std', 'raw_advantage_mean', 'raw_advantage_sd',
            'rollout_value_mean', 'gae_target_mean', 'post_update_gae_target_rmse',
        ])
        probe_writer = csv.DictWriter(probe_file, fieldnames=[
            'probe_step', 'steps', 'action_std', 'value_mean', 'return_mean',
            'value_rmse', 'value_bias', 'mean_sampling_se',
            'return_above_unscaled_bound_fraction',
        ])
        metrics_writer.writeheader()
        probe_writer.writeheader()

        def save_probe(actor, critic, log_std, probe_step):
            metrics = probe_values(actor, critic, log_std, options.value_scale, starts, probe_env)
            probe_writer.writerow({'probe_step': probe_step, 'steps': steps, **metrics})
            probe_file.flush()

        def update_policy(actor, critic, log_std, data, args):
            nonlocal steps, next_probe
            _, critic_states, _, _, _, _, action_std, advantages, returns = data
            if steps == 0:
                save_probe(actor, critic, log_std, probe_step=0)
            original_update(actor, critic, log_std, data, args)
            steps += len(advantages)
            with torch.no_grad():
                fitted_values = args.value_scale * critic(critic_states)[-1].squeeze(-1)
            metrics_writer.writerow({
                'steps': steps,
                'action_std': action_std.item(),
                'raw_advantage_mean': advantages.mean().item(),
                'raw_advantage_sd': advantages.std(unbiased=False).item(),
                'rollout_value_mean': (returns - advantages).mean().item(),
                'gae_target_mean': returns.mean().item(),
                'post_update_gae_target_rmse': (fitted_values - returns).square().mean().sqrt().item(),
            })
            metrics_file.flush()
            if steps >= min(next_probe, options.steps):
                save_probe(actor, critic, log_std, probe_step=min(next_probe, options.steps))
                next_probe += PROBE_INTERVAL

        ppo.update_policy = update_policy
        sys.argv = [
            sys.argv[0], '--width', str(KAN_WIDTH), '--seed', str(options.seed),
            '--steps', str(options.steps), '--eval-episodes', '20',
            '--actor-init', 'orthogonal-steep', '--actor-init-gain', str(options.actor_init_sensitivity),
            '--value-scale', str(options.value_scale), '--output-dir', str(options.output_dir),
        ]
        if options.critic_lr is not None:
            sys.argv += ['--critic-lr', str(options.critic_lr)]
        if options.initial_action_std is not None:
            ppo.INITIAL_ACTION_LOG_STD = log(options.initial_action_std)
        try:
            ppo.main()
        finally:
            ppo.INITIAL_ACTION_LOG_STD = original_log_std
            ppo.update_policy = original_update


if __name__ == '__main__':
    main()
