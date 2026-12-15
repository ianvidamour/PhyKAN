"""Verify paired critic experiments and probe values on independent resets."""

import argparse
import csv
from collections import defaultdict

import numpy as np
import torch

from replay_raw_checkpoints import DIRECTORY, TRAINER_DIR, equilibrium_probe, plant_jacobian
import KAN_CartPole_continuous_PPO as ppo
from KAN_CartPole_continuous_PPO_MLP import PPO_MLP
from diagnose_ppo_critic import normalised_batch, rollout


def load_weights(model, weights):
    with torch.no_grad():
        for parameter, saved in zip(model.filter_params, weights, strict=True):
            parameter.copy_(saved)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-gains', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    low = np.load(TRAINER_DIR / 'LowFilterVals.npy')
    high = np.load(TRAINER_DIR / 'HighFilterVals.npy')
    env = ppo.CartpoleEnvironment()
    plant = plant_jacobian(env)
    starts = np.random.default_rng(2027).uniform(-0.05, 0.05, (32, 4))
    starts_batch = normalised_batch(starts)
    repeats = 16
    rows = defaultdict(list)
    sweep_root = DIRECTORY.parent
    diagnostics = DIRECTORY
    prefix = ''
    actor_type = ppo.PhyKAN_actor
    kan_critic = ppo.PhyKAN_critic
    if args.output_gains:
        sweep_root = sweep_root / 'OutputGains'
        diagnostics = sweep_root / DIRECTORY.name
        prefix = 'Output Gains, '
        actor_type = ppo.PhyKAN_output_gain_actor
        kan_critic = ppo.PhyKAN_output_gain_critic

    for seed in range(10):
        suffix = f'{prefix}N=2, Seed={seed}'
        baseline_folder = sweep_root / 'Sweep_1L' / f'N=2, Seed={seed}'
        for condition, folder, critic_type in (
            ('PhyKAN, scale 1', baseline_folder, kan_critic),
            ('PhyKAN, scale 16', diagnostics / f'Scale=16, Seed={seed}', kan_critic),
            ('Tanh MLP, scale 1', diagnostics / f'MLP critic, Seed={seed}', PPO_MLP),
        ):
            evaluation = np.load(folder / f'PPO Evaluation Trial Lengths, {suffix}.npy')
            training = np.load(folder / f'PPO Training Trial Lengths, {suffix}.npy')
            checkpoint = torch.load(folder / f'PPO Networks, {suffix}.pt', weights_only=True)
            assert checkpoint['steps'] == 100_000 and checkpoint['shape'] == [4, 2, 1]
            assert evaluation.shape == (20,)
            assert np.all((evaluation >= 1) & (evaluation <= ppo.MAX_EPISODE_STEPS))
            if folder == baseline_folder and seed in (0, 2, 4, 8):
                repeat = diagnostics / f'Scale=1, Seed={seed}'
                for kind, expected in (('Evaluation', evaluation), ('Training', training)):
                    saved = np.load(repeat / f'PPO {kind} Trial Lengths, {suffix}.npy')
                    np.testing.assert_array_equal(saved, expected, err_msg=str(repeat))

            actor = actor_type(checkpoint['shape'], ppo.FILTERS_PER_UNIT, low, high)
            critic = critic_type(checkpoint['critic_shape'], ppo.FILTERS_PER_UNIT, low, high, lr=1e-3)
            load_weights(actor, checkpoint['actor_filters'])
            load_weights(critic, checkpoint['critic_filters'])
            if args.output_gains:
                with torch.no_grad():
                    actor.output_gains.copy_(checkpoint['actor_output_gains'])
                    if critic_type is kan_critic:
                        critic.output_gains.copy_(checkpoint['critic_output_gains'])
            action_std = checkpoint['log_std'].exp().item()
            with torch.no_grad():
                values = checkpoint['value_scale'] * critic(starts_batch)[-1].squeeze(-1).numpy()
            returns = rollout(
                env, actor, np.repeat(starts, repeats, axis=0), action_std, np.random.default_rng(2028)
            ).reshape(len(starts), repeats).mean(axis=1)
            _, radius = equilibrium_probe(actor, plant)
            rows[condition].append({
                'condition': condition,
                'seed': seed,
                'mean_evaluation_steps': evaluation.mean(),
                'capped_evaluation': (evaluation == ppo.MAX_EPISODE_STEPS).sum(),
                'capped_training': (training == ppo.MAX_EPISODE_STEPS).sum(),
                'best_spectral_radius': radius,
                'final_action_std': action_std,
                'reset_value_mean': values.mean(),
                'reset_return_mean': returns.mean(),
                'reset_value_bias': (values - returns).mean(),
                'reset_value_rmse': np.sqrt(np.mean((values - returns) ** 2)),
                'reset_return_above_unscaled_bound_fraction': (returns > 6).mean(),
            })

    with (diagnostics / 'critic_probe_summary.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=next(iter(rows.values()))[0].keys())
        writer.writeheader()
        for records in rows.values():
            writer.writerows(records)

    baseline = np.array([r['mean_evaluation_steps'] for r in rows['PhyKAN, scale 1']])
    for condition, records in rows.items():
        performance = np.array([r['mean_evaluation_steps'] for r in records])
        print(
            f'{condition}: mean {performance.mean():.1f}, '
            f'{sum(r["capped_evaluation"] == 20 for r in records)}/10 fully capped, '
            f'{sum(r["best_spectral_radius"] < 1 for r in records)}/10 locally stable, '
            f'{(performance > baseline).sum()} improved / {(performance < baseline).sum()} worse, '
            f'reset value RMSE {np.mean([r["reset_value_rmse"] for r in records]):.1f}'
        )


if __name__ == '__main__':
    main()
