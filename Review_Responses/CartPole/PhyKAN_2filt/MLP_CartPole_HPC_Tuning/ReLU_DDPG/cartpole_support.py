"""Shared CartPole experiment settings and state preparation."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch


MAX_EPISODE_STEPS = 500
STATE_LIMITS = (2.4, 3.0, 0.418, 5.0)
STATE_SCALE = np.array(STATE_LIMITS, dtype=np.float32)


def normalise_state(state):
    state_values = np.asarray(state).reshape(-1)
    if state_values.size < STATE_SCALE.size:
        raise ValueError(
            f'Expected at least {STATE_SCALE.size} CartPole state values, '
            f'got {state_values.size}'
        )
    scale = np.asarray(STATE_LIMITS, dtype=state_values.dtype)
    return state_values[:STATE_SCALE.size] / scale


def normalise_state_tensor(state):
    state_values = np.asarray(state, dtype=np.float32).reshape(-1)
    if state_values.size < STATE_SCALE.size:
        raise ValueError(
            f'Expected at least {STATE_SCALE.size} CartPole state values, '
            f'got {state_values.size}'
        )
    return torch.from_numpy(state_values[:STATE_SCALE.size] / STATE_SCALE)


def save_ddpg_result(paths, actor_model, critic_model, trial_lengths):
    actor_path, critic_path, trial_path = paths
    with TemporaryDirectory(dir=trial_path.parent) as temporary:
        staged_actor = Path(temporary) / actor_path.name
        staged_critic = Path(temporary) / critic_path.name
        staged_trial = Path(temporary) / trial_path.name
        torch.save(actor_model, staged_actor)
        torch.save(critic_model, staged_critic)
        np.save(staged_trial, trial_lengths)
        # The trial file is the completion marker. Publish it after both models.
        trial_path.unlink(missing_ok=True)
        staged_actor.replace(actor_path)
        staged_critic.replace(critic_path)
        staged_trial.replace(trial_path)
