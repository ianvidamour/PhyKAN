"""Compare small PPO critics on shared Monte Carlo state-value targets."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
import torch
from torch.nn import functional as F

import KAN_CartPole_continuous_PPO as ppo
from KAN_CartPole_continuous_PPO_MLP import PPO_MLP


DIRECTORY = Path(__file__).resolve().parent
REFERENCE_ACTOR = (
    DIRECTORY / 'PPO_Results' / 'MLP_Sweep' / 'Parameters=193, Width=8, Seed=0'
    / 'PPO Networks, N=8, Seed=0.pt'
)
NOISE_LEVELS = (0.05, 0.60)
TRAINING_EPISODES_PER_NOISE = 64
TEST_EPISODES_PER_NOISE = 32
STATES_PER_EPISODE = 8
RETURN_REPEATS = 16
GAMMA = 0.99
BATCH_SIZE = 64
UPDATE_COUNTS = (0, 16, 160, 640, 1600, 3200)
FIT_SEEDS = range(5)
VALUE_SCALE = 16.0
KAN_WIDTH = 3
KAN_OUTPUT_BOUND = KAN_WIDTH * ppo.FILTERS_PER_UNIT * 1.5
CONFIGURATIONS = (
    ('PhyKAN', ppo.PhyKAN_critic, KAN_WIDTH, 1.0, '#007A3D'),
    ('Tanh MLP', PPO_MLP, 8, 1.0, '#1F77B4'),
    ('PhyKAN, scale 16', ppo.PhyKAN_critic, KAN_WIDTH, VALUE_SCALE, '#007A3D'),
    ('Tanh MLP, scale 16', PPO_MLP, 8, VALUE_SCALE, '#1F77B4'),
)


def normalised_batch(states):
    return torch.from_numpy(states.astype(np.float32) / ppo.STATE_SCALE)


@torch.no_grad()
def rollout(env, actor, starts, action_std, rng, record_states=False):
    """Simulate independent finite-horizon trajectories from the supplied states."""
    states = starts.copy()
    active = np.arange(len(states))
    returns = np.zeros(len(states))
    horizon = ppo.MAX_EPISODE_STEPS
    if record_states:
        trajectories = np.empty((len(states), horizon, starts.shape[1]))
        lengths = np.zeros(len(states), dtype=int)

    for step in range(horizon):
        if not active.size:
            break
        if record_states:
            trajectories[active, step] = states[active]
            lengths[active] += 1
        mean = actor(normalised_batch(states[active]))[-1].squeeze(-1).numpy()
        actions = np.tanh(mean + action_std * rng.standard_normal(len(states))[active])
        observations = states[active].T
        # CartPole applies five Euler substeps per environment transition.
        for _ in range(5):
            observations = env.integrate(actions, *observations)
        upright = np.fromiter(
            map(env.failure_check, *observations), dtype=bool, count=len(active)
        )
        reward = np.where(upright, env.reward_shaping(observations, 1), -1.0)
        returns[active] += GAMMA ** step * reward
        states[active] = np.asarray(observations).T
        active = active[upright]

    if record_states:
        return [trajectory[:length] for trajectory, length in zip(trajectories, lengths)]
    return returns


def sample_states(env, actor, episodes, rng):
    """Draw states from whole episodes, with separate episodes for each split."""
    sampled = []
    for action_std in NOISE_LEVELS:
        starts = np.array([env.reset()[:4] for _ in range(episodes)])
        trajectories = rollout(env, actor, starts, action_std, rng, record_states=True)
        for states in trajectories:
            indices = rng.choice(len(states), min(STATES_PER_EPISODE, len(states)), replace=False)
            sampled.append(states[indices])
    return np.concatenate(sampled)


def measure(prediction, returns, high_value):
    target = returns.mean(axis=1)
    return {
        'test_rmse': np.sqrt(np.mean((prediction - target) ** 2)),
        'test_rank_correlation': spearmanr(prediction, target).statistic,
        'high_value_prediction': prediction[high_value].mean(),
        'test_prediction_sd': prediction.std(),
    }


def fit(critic, scale, train_states, train_targets, test_states, test_returns, seed):
    rng = torch.Generator().manual_seed(seed)
    targets = torch.as_tensor(train_targets, dtype=torch.float32) / scale
    evaluation_target = test_returns.mean(axis=1)
    # Use a separate half of the replicates to select high-value states.
    selection_target = test_returns[:, :RETURN_REPEATS // 2].mean(axis=1)
    high_value = selection_target >= np.quantile(selection_target, 0.75)
    measurements = []
    batches = iter(())
    for update in range(UPDATE_COUNTS[-1] + 1):
        if update in UPDATE_COUNTS:
            with torch.no_grad():
                prediction = scale * critic(test_states)[-1].squeeze(-1).numpy()
            metrics = measure(prediction, test_returns, high_value)
            metrics['high_value_target'] = test_returns[high_value, RETURN_REPEATS // 2:].mean()
            metrics['target_above_kan_bound_fraction'] = (evaluation_target > KAN_OUTPUT_BOUND).mean()
            metrics['mean_state_return_sd'] = test_returns.std(axis=1, ddof=1).mean()
            metrics['split_half_target_rank_correlation'] = spearmanr(
                selection_target, test_returns[:, RETURN_REPEATS // 2:].mean(axis=1)
            ).statistic
            measurements.append({'updates': update, **metrics})
        if update == UPDATE_COUNTS[-1]:
            break
        batch = next(batches, None)
        if batch is None:
            batches = iter(torch.randperm(len(train_states), generator=rng).split(BATCH_SIZE))
            batch = next(batches)
        value = critic(train_states[batch])[-1].squeeze(-1)
        loss = F.mse_loss(value, targets[batch])
        critic.filter_optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.filter_params, 0.5, error_if_nonfinite=True)
        critic.filter_optim.step()
    return measurements


def plot_fit(rows, destination):
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout='constrained')
    for axis, action_std in zip(axes, NOISE_LEVELS):
        for name, _, _, scale, colour in CONFIGURATIONS:
            errors = np.array([
                [row['test_rmse'] for row in rows if row['critic'] == name
                 and row['action_std'] == action_std and row['updates'] == update]
                for update in UPDATE_COUNTS
            ])
            mean = errors.mean(axis=1)
            sd = errors.std(axis=1, ddof=1)
            linestyle = '--' if scale > 1.0 else '-'
            axis.plot(UPDATE_COUNTS, mean, color=colour, linestyle=linestyle,
                      marker='o', label=name, markersize=4)
            axis.fill_between(UPDATE_COUNTS, mean - sd, mean + sd, color=colour, alpha=0.15)
        axis.set_xscale('symlog', linthresh=16)
        ticks = (0, 16, 160, 640, 3200)
        axis.set_xticks(ticks, labels=[str(update) for update in ticks])
        axis.set_ylim(bottom=0)
        axis.set_title(f'Pre-tanh action SD = {action_std:.2f}')
        axis.set_xlabel('Critic updates')
        axis.grid(alpha=0.2)
        axis.spines[['top', 'right']].set_visible(False)
    figure.supylabel('Held-out RMSE (discounted reward)')
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc='outside lower center', ncols=4, frameon=False)
    figure.savefig(destination / 'ppo_critic_fit.png', dpi=240)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    np.random.seed(2026)
    rng = np.random.default_rng(2026)
    low = np.load(DIRECTORY / 'LowFilterVals.npy', allow_pickle=False)
    high = np.load(DIRECTORY / 'HighFilterVals.npy', allow_pickle=False)
    checkpoint = torch.load(REFERENCE_ACTOR, map_location='cpu', weights_only=True)
    actor = PPO_MLP(checkpoint['shape'], ppo.FILTERS_PER_UNIT, low, high, lr=1e-3)
    with torch.no_grad():
        for parameter, saved in zip(actor.filter_params, checkpoint['actor_filters'], strict=True):
            parameter.copy_(saved)

    env = ppo.CartpoleEnvironment()
    train_states = sample_states(env, actor, TRAINING_EPISODES_PER_NOISE, rng)
    test_states = sample_states(env, actor, TEST_EPISODES_PER_NOISE, rng)
    print(f'{len(train_states)} training states, {len(test_states)} held-out states', flush=True)
    starts = np.repeat(np.concatenate((train_states, test_states), axis=0), RETURN_REPEATS, axis=0)
    rows = []
    for action_std in NOISE_LEVELS:
        # Common random numbers across noise levels and common labels within each level.
        returns = rollout(env, actor, starts, action_std, np.random.default_rng(2027))
        returns = returns.reshape(-1, RETURN_REPEATS)
        train_returns, test_returns = np.split(returns, [len(train_states)])
        for name, cls, width, scale, _ in CONFIGURATIONS:
            for seed in FIT_SEEDS:
                torch.manual_seed(seed)
                model = cls([4, width, width, width, 1], ppo.FILTERS_PER_UNIT, low, high, lr=1e-3)
                measurements = fit(
                    model, scale, normalised_batch(train_states), train_returns.mean(axis=1),
                    normalised_batch(test_states), test_returns, seed,
                )
                rows.extend({'critic': name, 'action_std': action_std, 'seed': seed, **row}
                            for row in measurements)
                print(f'{action_std:.2f}, {name}, seed {seed}: '
                      f'RMSE {measurements[-1]["test_rmse"]:.2f}', flush=True)

    with (args.output_dir / 'ppo_critic_fit.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_fit(rows, args.output_dir)


if __name__ == '__main__':
    main()
