"""Continuous CartPole of the arXiv:2606.23742 repository (Review_Responses/CartPole).

Physics: cart 1 kg, pole 0.1 kg, half-length 0.5 m, g = 9.8, force = 5 * action with action
in [-1, 1]; five semi-implicit Euler sub-steps of 0.02 s per action.
Failure: |x| > 2.4 m or |theta| > angle_limit after the step (reward -1, episode ends).
The standard angle_limit is 0.2095 rad (12 degrees); a larger value lets the pole swing further.
Otherwise reward = 1 - |x| - 0.1|x_dot| - |theta| - 0.5|theta_dot| of the new state.
Episodes are capped at 500 steps (one step = 0.1 s simulated, so 50 s).
Starts: all four state variables uniform in [-start_range, start_range]; standard 0.05.
The network sees each state variable divided by STATE_SCALE (kept the same for every angle limit).
The same physics is in cartpole.hpp for the C++ trainer.
"""
import math

import numpy as np

from common.seeds import words

MAX_STEPS = 500
STANDARD_ANGLE = 0.2095
STANDARD_START = 0.05
STATE_SCALE = (2.4, 3.0, 0.418, 5.0)

_MC, _M, _L, _G, _DT = 1.0, 0.1, 0.5, 9.8, 0.02


def _integrate(force, x, xd, th, thd):
    s, c = math.sin(th), math.cos(th)
    drive = (force + _M * _L * thd * thd * s) / (_MC + _M)
    thdd = (_G * s - c * drive) / (_L * (4 / 3 - _M * c * c / (_MC + _M)))
    xd = xd + _DT * (drive - _M * _L * thdd * c / (_MC + _M))
    thd = thd + _DT * thdd
    return x + _DT * xd, xd, th + _DT * thd, thd


class CartPole:
    def __init__(self, seed, angle_limit=STANDARD_ANGLE, start_range=STANDARD_START):
        self.rng = np.random.RandomState(words(seed))
        self.angle_limit = angle_limit
        self.start_range = start_range

    def reset(self):
        return tuple(self.rng.uniform(-self.start_range, self.start_range, 4))

    def failed(self, state):
        return abs(state[0]) > 2.4 or abs(state[2]) > self.angle_limit

    def step(self, state, action):
        """Return (new_state, reward, failed) for an action in [-1, 1]."""
        force = 5.0 * action
        for _ in range(5):
            state = _integrate(force, *state)
        if self.failed(state):
            return state, -1.0, True
        x, xd, th, thd = state
        return state, 1.0 - abs(x) - 0.1 * abs(xd) - abs(th) - 0.5 * abs(thd), False


def observe(state):
    return [v / s for v, s in zip(state, STATE_SCALE)]


class Task:
    """What the trainers need to know about CartPole (common/ppo.py and the C++ trainer)."""
    inputs = 4
    max_steps = MAX_STEPS

    def __init__(self, angle_limit=STANDARD_ANGLE, start_range=STANDARD_START):
        if not 0 < start_range < angle_limit:
            raise ValueError("start range must be positive and below the angle limit (radians)")
        self.angle_limit = angle_limit
        self.start_range = start_range
        self.params = [angle_limit]            # passed to cartpole.hpp

    def make(self, seed):
        return CartPole(seed, self.angle_limit, self.start_range)

    @staticmethod
    def observe(state):
        return observe(state)
