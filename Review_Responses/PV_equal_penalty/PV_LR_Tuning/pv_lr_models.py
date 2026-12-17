"""PV training updates for the learning-rate and parameter-budget sweeps."""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from PhyKAN_Util_actorcritic import PhyKAN_actor, PhyKAN_critic
from pv_support import (
    MAX_VOLTAGE,
    STATE_SIZE,
    add_experience,
    evaluate_actor_power,
    find_power_curve,
    reward_matched_penalty_training,
    step_agent,
)


GAMMA = 0.75
TARGET_UPDATE_RATE = 0.001
REWARD = reward_matched_penalty_training


def soft_update(target, source):
    return target * (1 - TARGET_UPDATE_RATE) + source * TARGET_UPDATE_RATE


def make_kan(hidden_widths, filters, actor_lr, critic_lr, data_dir):
    low = np.load(data_dir / 'LowFilterVals.npy')
    high = np.load(data_dir / 'HighFilterVals.npy')
    actor_shape = [STATE_SIZE, *hidden_widths, 1]
    critic_shape = [STATE_SIZE + 1, *hidden_widths, 1]
    critic = PhyKAN_critic(critic_shape, filters, low, high, lr=critic_lr)
    actor = PhyKAN_actor(actor_shape, filters, low, high, load_model=critic, lr=actor_lr)
    prediction = PhyKAN_critic(critic_shape, filters, low, high)
    for layer, params in enumerate(critic.filter_params):
        prediction.filter_params[layer] = nn.Parameter(params.detach().clone())
    return actor, critic, prediction


def make_mlp(hidden_widths, actor_lr, critic_lr):
    # The original MLP classes initialise their weights in double precision.
    from MLP_PV_Control_continuous_HPC import ActorNet, CriticNet

    actor_shape = [STATE_SIZE, *hidden_widths, 1]
    critic_shape = [STATE_SIZE + 1, *hidden_widths, 1]
    critic = CriticNet(critic_shape, critic_lr)
    prediction = CriticNet(critic_shape, 1e-3)
    for layer in range(critic.Nlayers):
        prediction.weights[layer] = critic.weights[layer].clone()
        prediction.biases[layer] = critic.biases[layer].clone()
    actor = ActorNet(actor_shape, actor_lr, critic)
    return actor, critic, prediction


def update_kan(actor, critic, prediction, current_inputs, next_states, rewards):
    with torch.no_grad():
        next_actions = actor(next_states)[-1]
        next_q = prediction(torch.cat((next_actions, next_states), dim=1))[-1]
        targets = (rewards + GAMMA * next_q).float()
    critic_loss, _, _ = critic.train(current_inputs, targets)
    with torch.no_grad():
        for layer, params in enumerate(critic.filter_params):
            updated = soft_update(prediction.filter_params[layer], params)
            prediction.filter_params[layer] = nn.Parameter(updated)
    actor_loss = actor.train_actor_critic(current_inputs[:, 1:])
    return critic_loss, actor_loss


def update_mlp(actor, critic, prediction, current_inputs, next_states, rewards):
    with torch.no_grad():
        next_actions = actor(next_states)
        next_q = prediction(torch.cat((next_actions, next_states), dim=1))
        targets = (rewards + GAMMA * next_q).double()
    critic_loss = critic.train(current_inputs, targets)
    with torch.no_grad():
        for layer in range(critic.Nlayers):
            prediction.biases[layer] = soft_update(prediction.biases[layer], critic.biases[layer])
            prediction.weights[layer] = soft_update(prediction.weights[layer], critic.weights[layer])
    actor_loss = actor.train(current_inputs[:, 1:])
    return critic_loss, actor_loss


def train_and_evaluate(depth, filters, width, actor_lr, critic_lr, run, evaluation_seed,
                       data_dir: Path, *, episodes=2000, evaluation_episodes=100, reward_function=REWARD):
    """Run one seeded trial and return its normalised power and actor parameter count."""
    torch.set_default_device('cpu')
    torch.set_default_dtype(torch.float64 if filters is None else torch.float32)
    np.random.seed(run)
    torch.manual_seed(run)
    hidden_widths = [width] * depth
    power_data = np.load(data_dir / 'power_data.npy')
    current_data = np.load(data_dir / 'current_data.npy')

    if filters is None:
        actor, critic, prediction = make_mlp(hidden_widths, actor_lr, critic_lr)
        update = update_mlp
        actor_params = actor.weights + actor.biases
    else:
        actor, critic, prediction = make_kan(hidden_widths, filters, actor_lr, critic_lr, data_dir)
        update = update_kan
        actor_params = actor.filter_params

    next_state_start = 1 + STATE_SIZE
    reward_column = next_state_start + STATE_SIZE
    replay_buffer = np.zeros((1, reward_column + 1))
    for episode in range(episodes):
        if filters is None and len(replay_buffer) > 100000:
            replay_buffer = replay_buffer[-10000:]
        curve_index = np.random.randint(len(power_data))
        power_curve = power_data[curve_index]
        current_curve = current_data[curve_index]
        start_voltage = np.random.ranf() * MAX_VOLTAGE
        _, current, ratio = find_power_curve(power_curve, current_curve, start_voltage)
        state = np.array([start_voltage, current, 0.0, ratio])
        new_state, action, reward, ratio, _ = step_agent(
            state, actor, power_curve, current_curve, ratio, reward_function,
            clip_voltage=True, scalar_action=True,
        )
        replay_buffer[:1] = add_experience(replay_buffer[:0], action, state, new_state, reward)
        state = new_state

        episode_reward = 0.0
        for step in range(50):
            new_state, action, reward, ratio, _ = step_agent(
                state, actor, power_curve, current_curve, ratio, reward_function,
                clip_voltage=True, scalar_action=True,
            )
            replay_buffer = add_experience(replay_buffer, action, state, new_state, reward)
            indices = np.random.randint(len(replay_buffer), size=min(50, len(replay_buffer)))
            batch = torch.from_numpy(replay_buffer[np.concatenate(([-1], indices))])
            losses = update(actor, critic, prediction, batch[:, :next_state_start],
                            batch[:, next_state_start:reward_column], batch[:, -1:])
            if not np.isfinite(losses).all():
                raise FloatingPointError(f'Non-finite training loss at episode {episode}, step {step}')
            state = new_state
            episode_reward += reward
        if episode % 50 == 0 or episode == episodes - 1:
            print(f'Episode {episode + 1}/{episodes}: reward {episode_reward:.6g}', flush=True)

    np.random.seed(evaluation_seed)
    with torch.no_grad():
        score = evaluate_actor_power(actor, power_data, current_data, reward_function,
                                     episodes=evaluation_episodes, clip_voltage=False, scalar_action=False)
    if not np.isfinite(score):
        raise FloatingPointError('Non-finite evaluation score')
    return float(score), sum(params.numel() for params in actor_params)
