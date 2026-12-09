"""Shared CartPole experiment settings and state preparation."""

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
