import unittest
from pathlib import Path

import numpy as np
import torch

from cartpole_support import MAX_EPISODE_STEPS, STATE_SCALE, normalise_state, normalise_state_tensor
from KAN_CartPole_continuous_PPO import evaluate_policy
from PhyKAN_Util_actorcritic import PhyKAN_actor, PhyKAN_critic
from PhyKAN_Util_actorcritic_linear_output import PhyKAN_output_gain_actor, PhyKAN_output_gain_critic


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
    def assert_output_gains_multiply_final_edges(self, model_class, gain_class, discrete):
        script_dir = Path(__file__).resolve().parent
        low_values = np.load(script_dir / 'LowFilterVals.npy')
        high_values = np.load(script_dir / 'HighFilterVals.npy')
        model = gain_class([2, 3, 1], 2, low_values, high_values)
        baseline = model_class([2, 3, 1], 2, low_values, high_values)
        with torch.no_grad():
            for parameter, saved in zip(baseline.filter_params, model.filter_params, strict=True):
                parameter.copy_(saved)

        states = torch.tensor([[0.2, -0.4], [-0.1, 0.7]])
        with torch.no_grad():
            model.output_gains.copy_(torch.tensor([[7.0], [-3.5], [2.25]]))
        gained_output = model(states, discrete=discrete)[-1]
        edge_outputs = []
        for edge in range(baseline.KANshape[-2]):
            mask = torch.zeros_like(baseline.edge_mask[-1])
            mask[edge, 0] = 1
            original_mask = baseline.edge_mask[-1]
            baseline.edge_mask[-1] = mask
            edge_outputs.append(baseline(states, discrete=discrete)[-1].squeeze(-1))
            baseline.edge_mask[-1] = original_mask
        expected = sum(
            model.output_gains[edge, 0] * edge_output
            for edge, edge_output in enumerate(edge_outputs)
        ).unsqueeze(-1)

        torch.testing.assert_close(gained_output, expected)
        torch.testing.assert_close(model.filter_params[-1], baseline.filter_params[-1])

    def test_actor_output_gains_are_unbounded_edge_multipliers(self):
        self.assert_output_gains_multiply_final_edges(PhyKAN_actor, PhyKAN_output_gain_actor, False)

    def test_critic_output_gains_are_unbounded_discrete_edge_multipliers(self):
        self.assert_output_gains_multiply_final_edges(PhyKAN_critic, PhyKAN_output_gain_critic, True)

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
