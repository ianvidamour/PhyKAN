"""Replay the seeded PV trials and save learning traces for offline diagnostics."""

import argparse
import csv
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch

PV_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PV_DIR), str(PV_DIR / 'PV_LR_Tuning')]

from pv_lr_models import REWARD, make_kan, update_kan
from pv_support import (
    MAX_VOLTAGE, MIN_VOLTAGE, STATE_SIZE, evaluate_actor_power, find_power_curve,
    state_normalisation, step_agent,
)


ACTOR_LR = 0.001
CRITIC_LRS = {
    'baseline': 0.01,
    'lower_critic_lr': 0.003,
    'scaled_critic_action': 0.01,
    'symmetric_exploration': 0.01,
    'swapped_actor_init': 0.01,
    'swapped_critic_init': 0.01,
    'swapped_both_init': 0.01,
}
WIDTH = 20
FILTERS = 6
UPDATES_PER_EPISODE = 50
CRITIC_ACTION_SCALE = 10.0
EXPLORATION_FRACTION = 0.2
EXPLORATION_ACTION_V = 2.0


class FixedAction:
    def __init__(self, voltage_delta):
        self.action = torch.tensor([[voltage_delta]])

    def forward(self, inputs):
        return self.action


def behaviour_actor(actor, rng, exploration_actions):
    draw = rng.random_sample()
    if draw < EXPLORATION_FRACTION:
        index = int(draw >= EXPLORATION_FRACTION / 2)
        return exploration_actions[index]
    return actor


def scale_critic_action(model):
    forward = model.forward

    def forward_scaled(state_action, discrete=False):
        scaled_inputs = torch.cat(
            (state_action[:, :1] / CRITIC_ACTION_SCALE, state_action[:, 1:]), dim=1
        )
        return forward(scaled_inputs, discrete=discrete)

    model.forward = forward_scaled


def replace_initialisation(models, condition, donor_seed, critic_lr):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(donor_seed)
        donors = make_kan([WIDTH], FILTERS, ACTOR_LR, critic_lr, PV_DIR)
    replaced_indices = {
        'swapped_actor_init': (0,),
        'swapped_critic_init': (1, 2),
        'swapped_both_init': (0, 1, 2),
    }
    with torch.no_grad():
        for index in replaced_indices[condition]:
            for destination, source in zip(models[index].filter_params, donors[index].filter_params):
                destination.copy_(source)


def write_transition(row, action, state, new_state, reward):
    row[0] = action.item()
    row[1:5] = state_normalisation(state)
    row[5:9] = state_normalisation(new_state)
    row[9] = reward


def save_snapshot(directory, episode, actor, critic, target):
    parameters = [
        [params.detach() for params in model.filter_params]
        for model in (actor, critic, target)
    ]
    torch.save(parameters, directory / f'{episode:04d}.pt')


def train(seed, condition, episodes, output, *, snapshot_every=50, actor_lr=ACTOR_LR,
          critic_lr=None):
    torch.set_num_threads(1)
    torch.set_default_device('cpu')
    torch.set_default_dtype(torch.float32)
    np.random.seed(seed)
    torch.manual_seed(seed)
    power = np.load(PV_DIR / 'power_data.npy')
    current = np.load(PV_DIR / 'current_data.npy')
    if critic_lr is None:
        critic_lr = CRITIC_LRS[condition]
    actor, critic, target = make_kan([WIDTH], FILTERS, actor_lr, critic_lr, PV_DIR)
    exploration_rng = None
    if condition == 'symmetric_exploration':
        exploration_rng = np.random.RandomState(50000 + seed)
        exploration_actions = (FixedAction(-EXPLORATION_ACTION_V), FixedAction(EXPLORATION_ACTION_V))
    if condition == 'scaled_critic_action':
        scale_critic_action(critic)
        scale_critic_action(target)
    if condition.startswith('swapped_'):
        if seed not in (0, 1):
            raise ValueError('The initialisation swaps compare seeds 0 and 1')
        replace_initialisation((actor, critic, target), condition, 1 - seed, critic_lr)
    directory = output / condition / f'seed_{seed}'
    directory.mkdir(parents=True, exist_ok=False)
    snapshot_dir = directory / 'snapshots'
    snapshot_dir.mkdir()
    save_snapshot(snapshot_dir, 0, actor, critic, target)

    # Same occupied replay rows, draw order and sampled minibatches as the grid.
    replay = np.empty((1 + UPDATES_PER_EPISODE * episodes, 2 * STATE_SIZE + 2))
    occupied = 1
    started = monotonic()
    fields = ['episode', 'curve', 'start_voltage', 'mean_power', 'boundary_fraction',
              'mean_action', 'mean_abs_action', 'critic_loss', 'actor_loss',
              'mean_reward', 'final_voltage', 'exploration_fraction']
    with (directory / 'training.csv').open('w', newline='', buffering=1) as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        for episode in range(1, episodes + 1):
            curve = np.random.randint(len(power))
            start = np.random.ranf() * MAX_VOLTAGE
            _, amperes, ratio = find_power_curve(power[curve], current[curve], start)
            state = np.array([start, amperes, 0., ratio])
            policy = actor if exploration_rng is None else behaviour_actor(
                actor, exploration_rng, exploration_actions
            )
            new_state, action, reward, ratio, _ = step_agent(
                state, policy, power[curve], current[curve], ratio, REWARD,
                clip_voltage=True, scalar_action=True,
            )
            write_transition(replay[0], action, state, new_state, reward)
            state = new_state

            transitions = np.empty((UPDATES_PER_EPISODE, 6))
            exploration_count = 0
            for step in range(UPDATES_PER_EPISODE):
                policy = actor if exploration_rng is None else behaviour_actor(
                    actor, exploration_rng, exploration_actions
                )
                exploration_count += policy is not actor
                new_state, action, reward, ratio, watts = step_agent(
                    state, policy, power[curve], current[curve], ratio, REWARD,
                    clip_voltage=True, scalar_action=True,
                )
                write_transition(replay[occupied], action, state, new_state, reward)
                occupied += 1
                indices = np.random.randint(occupied, size=min(50, occupied))
                batch = torch.from_numpy(replay[np.concatenate(([occupied - 1], indices))])
                losses = update_kan(actor, critic, target, batch[:, :5], batch[:, 5:9], batch[:, -1:])
                if not np.isfinite(losses).all():
                    raise FloatingPointError(f'Non-finite training loss at episode {episode}, step {step}')
                proposed_voltage = state[0] + action.item()
                boundary = not MIN_VOLTAGE < proposed_voltage < MAX_VOLTAGE
                transitions[step] = (watts, boundary, action.item(), *losses, reward)
                state = new_state

            watts, boundary, action, critic_loss, actor_loss, reward = transitions.mean(axis=0)
            writer.writerow(dict(
                episode=episode, curve=curve, start_voltage=start,
                mean_power=watts / power[curve].max(), boundary_fraction=boundary,
                mean_action=action, mean_abs_action=np.abs(transitions[:, 2]).mean(),
                critic_loss=critic_loss, actor_loss=actor_loss, mean_reward=reward,
                final_voltage=state[0], exploration_fraction=exploration_count / UPDATES_PER_EPISODE,
            ))
            if episode in (5, 10, 20) or episode % snapshot_every == 0 or episode == episodes:
                save_snapshot(snapshot_dir, episode, actor, critic, target)
                print(f'{condition} seed {seed} episode {episode}/{episodes} '
                      f'elapsed {monotonic() - started:.1f}s', flush=True)

    np.random.seed(1000 + seed)
    with torch.no_grad():
        score = evaluate_actor_power(actor, power, current, REWARD, clip_voltage=False, scalar_action=False)
    settings = dict(
        seed=seed, condition=condition, width=WIDTH, filters=FILTERS,
        actor_parameters=sum(p.numel() for p in actor.filter_params), actor_lr=actor_lr,
        critic_lr=critic_lr, episodes=episodes, historical_evaluation_seed=1000+seed,
        historical_evaluation_score=float(score), torch_version=str(torch.__version__),
        actor_initialisation_seed=1-seed if condition in ('swapped_actor_init', 'swapped_both_init') else seed,
        critic_initialisation_seed=1-seed if condition in ('swapped_critic_init', 'swapped_both_init') else seed,
        critic_action_scale=CRITIC_ACTION_SCALE if condition == 'scaled_critic_action' else 1.0,
        exploration_fraction=EXPLORATION_FRACTION if exploration_rng is not None else 0.0,
        elapsed_seconds=monotonic() - started,
    )
    (directory / 'result.json').write_text(json.dumps(settings, indent=2) + '\n')
    print(settings, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('condition', choices=CRITIC_LRS)
    parser.add_argument('seed', type=int)
    parser.add_argument('--episodes', type=int, default=2000)
    parser.add_argument('--output', type=Path, default=Path(__file__).parent / 'runs')
    args = parser.parse_args()
    train(args.seed, args.condition, args.episodes, args.output)
