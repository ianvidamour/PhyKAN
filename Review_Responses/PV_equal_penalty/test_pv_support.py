import unittest

import numpy as np
import torch

from KAN_PV_Control_architecture_sweep import reward_pv_training
from PV_LR_Tuning.pv_lr_models import REWARD as lr_training_reward
from pv_support import (
    KAN_NETWORK_WIDTHS,
    MAX_VOLTAGE,
    MIN_VOLTAGE,
    add_experience,
    evaluate_actor_power,
    find_power_curve,
    job_setting,
    reward_interpolation,
    reward_kan_evaluation,
    reward_kan_training,
    reward_mlp_evaluation,
    reward_mlp_matched_penalty_training,
    reward_mlp_training,
    state_normalisation,
    step_agent,
)


class ConstantActor:
    def __init__(self, action):
        self.action = action
        self.calls = 0

    def forward(self, inputs):
        self.calls += 1
        return torch.tensor([[self.action]], dtype=inputs.dtype)


class TestPVSupport(unittest.TestCase):
    def test_state_normalisation_preserves_non_scaled_coordinates(self):
        state = np.array([100.0, 4.5, -2.0, 0.75])

        np.testing.assert_array_equal(
            state_normalisation(state),
            [0.5, 0.5, -2.0, 0.75],
        )

    def test_lookup_interpolates_and_clips_voltage_index(self):
        power = np.array([0.0, 20.0, 40.0, 60.0])
        current = np.array([0.0, 2.0, 4.0, 6.0])

        self.assertEqual(find_power_curve(power, current, 0.3), (30.0, 3.0, 0.03))
        self.assertEqual(find_power_curve(power, current, -100.0), (0.0, 0.0, 0.0))
        self.assertEqual(find_power_curve(power, current, 0.7), (50.0, 5.0, 0.05))
        self.assertEqual(find_power_curve(power, current, 100.0), (40.0, 4.0, 0.04))

    def test_lookup_reports_non_finite_voltage_as_numerical_failure(self):
        curve = np.array([0.0, 1.0])

        for voltage in (np.nan, np.inf, -np.inf):
            with self.subTest(voltage=voltage):
                with self.assertRaisesRegex(FloatingPointError, 'Non-finite voltage'):
                    find_power_curve(curve, curve, voltage)

    def test_reward_variants_are_distinct(self):
        self.assertAlmostEqual(
            reward_kan_training(0.6, 0.5, MAX_VOLTAGE + 1.0),
            -0.04,
        )
        self.assertAlmostEqual(
            reward_mlp_training(0.6, 0.5, MAX_VOLTAGE + 1.0),
            -9.04,
        )
        self.assertAlmostEqual(
            reward_mlp_matched_penalty_training(
                0.6,
                0.5,
                MAX_VOLTAGE + 1.0,
            ),
            -0.04,
        )
        self.assertAlmostEqual(
            reward_mlp_training(-0.1, -0.2, 100.0),
            -0.1,
        )
        self.assertAlmostEqual(
            reward_kan_evaluation(0.6, 0.5, MAX_VOLTAGE + 1.0),
            -9.04,
        )
        self.assertAlmostEqual(
            reward_mlp_evaluation(0.6, 0.5, MAX_VOLTAGE + 1.0),
            -0.04,
        )
        self.assertAlmostEqual(
            reward_interpolation(0.6, 0.5, MAX_VOLTAGE + 1.0),
            -9.04,
        )

    def test_tuning_rewards_apply_minus_one_at_and_beyond_voltage_boundaries(self):
        for reward in (reward_pv_training, lr_training_reward):
            for voltage in (MIN_VOLTAGE - 1, MIN_VOLTAGE, MAX_VOLTAGE, MAX_VOLTAGE + 1):
                with self.subTest(reward=reward, voltage=voltage):
                    self.assertEqual(reward(0.5, 0.5, voltage), -0.5)
            self.assertEqual(reward(0.5, 0.5, 100.0), 0.5)
            self.assertEqual(reward(-0.25, -0.5, 100.0), -0.25)

    def test_training_and_evaluation_voltage_clipping_are_explicit(self):
        state = np.array([198.0, 2.0, 0.0, 0.2])
        power = np.arange(1000, dtype=float)
        current = np.ones(1000)

        clipped = step_agent(
            state,
            ConstantActor(5.0),
            power,
            current,
            state[3],
            reward_kan_training,
            clip_voltage=True,
            scalar_action=True,
        )
        unclipped = step_agent(
            state,
            ConstantActor(5.0),
            power,
            current,
            state[3],
            reward_kan_training,
            clip_voltage=False,
            scalar_action=True,
        )

        self.assertEqual(clipped[0][0], MAX_VOLTAGE)
        self.assertEqual(unclipped[0][0], 203.0)
        self.assertEqual(clipped[1].shape, (1,))
        self.assertEqual(unclipped[1].shape, (1,))

    def test_action_shape_can_preserve_evaluation_contract(self):
        state = np.array([20.0, 1.0, 0.0, 0.1])
        result = step_agent(
            state,
            ConstantActor(0.5),
            np.arange(1000, dtype=float),
            np.ones(1000),
            state[3],
            reward_kan_evaluation,
            clip_voltage=False,
            scalar_action=False,
        )

        self.assertEqual(result[1].shape, (1, 1))

    def test_replay_transition_columns_are_named_by_order(self):
        buffer = np.zeros((1, 10))
        appended = add_experience(
            buffer,
            [2.0],
            [100.0, 4.5, 1.0, 0.5],
            [102.0, 5.0, 2.0, 0.6],
            0.8,
        )

        self.assertEqual(appended.shape, (2, 10))
        np.testing.assert_array_equal(
            appended[-1],
            [2.0, 0.5, 0.5, 1.0, 0.5, 0.51, 5.0 / 9.0, 2.0, 0.6, 0.8],
        )

    def test_job_mapping_crosses_width_boundary(self):
        self.assertEqual(job_setting(0, KAN_NETWORK_WIDTHS), (2, 0))
        self.assertEqual(job_setting(11, KAN_NETWORK_WIDTHS), (20, 0))
        self.assertEqual(job_setting(12, KAN_NETWORK_WIDTHS), (2, 1))

    def test_evaluation_uses_initial_plus_recorded_transitions(self):
        np.random.seed(4)
        actor = ConstantActor(0.0)
        power = np.tile(np.arange(100, 200, dtype=float), (3, 10))[:, :100]
        current = np.ones_like(power)

        score = evaluate_actor_power(
            actor,
            power,
            current,
            reward_kan_evaluation,
            episodes=2,
            recorded_steps=3,
            clip_voltage=False,
            scalar_action=False,
        )

        self.assertTrue(np.isfinite(score))
        self.assertEqual(actor.calls, 8)

    def test_scalar_curve_selection_preserves_rng_draws(self):
        np.random.seed(9)
        array_draws = [int(np.random.randint(0, 2000, 1)[0]) for _ in range(20)]
        np.random.seed(9)
        scalar_draws = [int(np.random.randint(0, 2000)) for _ in range(20)]

        self.assertEqual(array_draws, scalar_draws)


if __name__ == '__main__':
    unittest.main()
