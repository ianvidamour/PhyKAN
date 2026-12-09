import unittest

import numpy as np
import torch

from cartpole_support import MAX_EPISODE_STEPS, STATE_SCALE, normalise_state, normalise_state_tensor
from KAN_CartPole_continuous_PPO import evaluate_policy


class ZeroActor:
    def __call__(self, states):
        return [torch.zeros((len(states), 1))]


class CountingEnvironment:
    def __init__(self, terminal_step=None):
        self.terminal_step = terminal_step
        self.step_count = 0

    def reset(self):
        self.step_count = 0
        return 0.0, 0.0, 0.0, 0.0, True

    def step_environment(self, action, x, xdot, theta, thetadot, upright):
        self.step_count += 1
        return self.step_count, xdot, theta, thetadot, True, np.array([1.0])

    def failure_check(self, x, xdot, theta, thetadot):
        return self.terminal_step is None or x < self.terminal_step


class TestCartPoleMethods(unittest.TestCase):
    def test_state_normalisation_uses_physical_scale_order(self):
        state = np.array([2.4, -3.0, 0.209, 2.5], dtype=np.float64)
        expected = np.array([1.0, -1.0, 0.5, 0.5], dtype=np.float64)

        np.testing.assert_allclose(normalise_state(state), expected)
        self.assertEqual(normalise_state(state).dtype, state.dtype)

    def test_tensor_normalisation_uses_float32(self):
        state = [2.4, 3.0, 0.418, 5.0, True]
        tensor = normalise_state_tensor(state)

        torch.testing.assert_close(tensor, torch.ones(4))
        self.assertEqual(tensor.dtype, torch.float32)

    def test_default_cap_is_shared(self):
        self.assertEqual(MAX_EPISODE_STEPS, 500)

    def test_state_scale_is_not_changed_during_normalisation(self):
        original_scale = STATE_SCALE.copy()
        normalise_state([1.0, 2.0, 3.0, 4.0])

        np.testing.assert_array_equal(STATE_SCALE, original_scale)

    def test_evaluation_counts_terminal_transition(self):
        lengths = evaluate_policy(CountingEnvironment(terminal_step=3), ZeroActor(), 2)

        np.testing.assert_array_equal(lengths, [3, 3])

    def test_evaluation_cap_is_five_hundred_transitions(self):
        lengths = evaluate_policy(CountingEnvironment(), ZeroActor(), 1)

        np.testing.assert_array_equal(lengths, [MAX_EPISODE_STEPS])


if __name__ == '__main__':
    unittest.main()
