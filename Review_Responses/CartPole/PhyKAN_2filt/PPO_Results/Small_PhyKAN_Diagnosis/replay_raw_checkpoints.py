"""Relate saved raw PhyKAN PPO evaluations to learned feedback and failure modes."""

import csv
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq
import torch


DIRECTORY = Path(__file__).resolve().parent
TRAINER_DIR = DIRECTORY.parents[1]
sys.path.insert(0, str(TRAINER_DIR))
import KAN_CartPole_continuous_PPO as ppo
from diagnose_ppo_critic import normalised_batch


def advance(env, action, observations):
    for _ in range(5):
        observations = env.integrate(action, *observations)
    return np.array(observations)


@torch.no_grad()
def evaluate(env, actor, seed, count):
    random = np.random.RandomState(seed + 1)
    observations = 0.1 * (random.random_sample((count, 4)) - 0.5)
    active = np.arange(count)
    lengths = np.zeros(count, dtype=int)
    cart_failures = np.zeros(count, dtype=bool)
    angle_failures = np.zeros(count, dtype=bool)
    for _ in range(ppo.MAX_EPISODE_STEPS):
        if not active.size:
            break
        states = observations[active]
        action = actor(normalised_batch(states))[-1].tanh().squeeze(-1).numpy()
        observations[active] = advance(env, action, states.T).T
        lengths[active] += 1
        cart_failures[active] = np.abs(observations[active, 0]) > 2.4
        angle_failures[active] = np.abs(observations[active, 2]) > 0.2095
        active = active[~(cart_failures[active] | angle_failures[active])]
    return lengths, cart_failures.sum(), angle_failures.sum()


def plant_jacobian(env):
    # The equations of motion are independent of cart position, so the
    # open-loop derivative is the same at each zero-force upright equilibrium.
    deltas = np.eye(5) * 1e-5
    return np.column_stack([
        (advance(env, plus[4], plus[:4]) - advance(env, minus[4], minus[:4])) / 2e-5
        for plus, minus in zip(deltas, -deltas)
    ])


def equilibrium_probe(actor, plant):
    def force_at_position(position):
        state = normalised_batch(np.array([[position, 0, 0, 0]]))
        with torch.no_grad():
            return actor(state)[-1].tanh().item()

    positions = np.linspace(-2.4, 2.4, 101)
    with torch.no_grad():
        states = np.zeros((len(positions), 4))
        states[:, 0] = positions
        forces = actor(normalised_batch(states))[-1].tanh().squeeze(-1).numpy()
    roots = list(positions[forces == 0])
    for i in np.flatnonzero(forces[:-1] * forces[1:] < 0):
        roots.append(brentq(force_at_position, positions[i], positions[i + 1], xtol=1e-6))

    radii = []
    for position in roots:
        state = normalised_batch(np.array([[position, 0, 0, 0]])).requires_grad_()
        slope, = torch.autograd.grad(actor(state)[-1].tanh().sum(), state)
        physical_slope = slope.detach().numpy() / ppo.STATE_SCALE
        closed_loop = plant[:, :4] + plant[:, 4:] @ physical_slope
        radii.append(np.abs(np.linalg.eigvals(closed_loop)).max())
    return len(roots), min(radii, default=float('nan'))


def main():
    torch.set_num_threads(1)
    env = ppo.CartpoleEnvironment()
    plant = plant_jacobian(env)
    low = np.load(TRAINER_DIR / 'LowFilterVals.npy')
    high = np.load(TRAINER_DIR / 'HighFilterVals.npy')
    fields = [
        'hidden_layers', 'width', 'seed', 'mean_evaluation_steps', 'capped_evaluation',
        'cart_limit_episodes', 'angle_limit_episodes', 'capped_training',
        'first_capped_training_end_step', 'upright_equilibria', 'best_spectral_radius',
    ]
    rows = []
    for depth in (1, 2, 3):
        name = 'Sweep' if depth == 3 else f'Sweep_{depth}L'
        for width in (2, 3, 4):
            for seed in range(10):
                suffix = f'N={width}, Seed={seed}'
                folder = DIRECTORY.parent / name / suffix
                saved = torch.load(folder / f'PPO Networks, {suffix}.pt', weights_only=True)
                actor = ppo.PhyKAN_actor(saved['shape'], ppo.FILTERS_PER_UNIT, low, high, lr=1e-3)
                with torch.no_grad():
                    for parameter, stored in zip(actor.filter_params, saved['actor_filters'], strict=True):
                        parameter.copy_(stored)
                evaluation = np.load(folder / f'PPO Evaluation Trial Lengths, {suffix}.npy')
                training = np.load(folder / f'PPO Training Trial Lengths, {suffix}.npy')
                replayed, cart_failures, angle_failures = evaluate(env, actor, seed, len(evaluation))
                np.testing.assert_array_equal(replayed, evaluation, err_msg=str(folder))
                roots, radius = equilibrium_probe(actor, plant)
                capped_training = training == ppo.MAX_EPISODE_STEPS
                rows.append({
                    'hidden_layers': depth, 'width': width, 'seed': seed,
                    'mean_evaluation_steps': evaluation.mean(),
                    'capped_evaluation': (evaluation == ppo.MAX_EPISODE_STEPS).sum(),
                    'cart_limit_episodes': cart_failures, 'angle_limit_episodes': angle_failures,
                    'capped_training': capped_training.sum(),
                    'first_capped_training_end_step': (
                        np.cumsum(training)[capped_training][0] if capped_training.any() else ''
                    ),
                    'upright_equilibria': roots, 'best_spectral_radius': radius,
                })
    with (DIRECTORY / 'checkpoint_replay.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f'Matched all saved deterministic episodes across {len(rows)} checkpoints.')


if __name__ == '__main__':
    main()
