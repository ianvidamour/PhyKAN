import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn as nn

from NN_CartPole_continuous_HPC_ReLU import (
    ACTIVATION_NAME,
    DEFAULT_OUTPUT_DIR,
    ReLUActorNet,
    ReLUCriticNet,
    result_paths,
)
from run_relu_sweep import complete


class TestReLUMethods(unittest.TestCase):
    def test_networks_use_relu_activation(self):
        critic = ReLUCriticNet([5, 3, 1], 1e-3)
        actor = ReLUActorNet([4, 3, 1], 1e-5, critic)

        self.assertIsInstance(critic.actfn, nn.ReLU)
        self.assertIsInstance(actor.actfn, nn.ReLU)

    def test_result_names_identify_relu_runs(self):
        paths = result_paths(0, Path('/tmp/results'))

        self.assertTrue(all(ACTIVATION_NAME in path.name for path in paths))
        self.assertEqual(
            paths[0].name,
            (
                'MLP Actor Network, CartPole Continous, Activation=ReLU, '
                'N=20, Run=0.pt'
            ),
        )
        self.assertEqual(
            paths[1].name,
            (
                'MLP Critic Network, CartPole Continous, Activation=ReLU, '
                'N=20, Run=0.pt'
            ),
        )
        self.assertEqual(
            paths[2].name,
            (
                'MLP Trial Lengths, CartPole Continous, Activation=ReLU, '
                'N=20, Run=0.npy'
            ),
        )

    def test_default_output_directory_is_separate_from_silu(self):
        self.assertEqual(
            DEFAULT_OUTPUT_DIR,
            Path(__file__).resolve().parent / 'Model_Data',
        )
        self.assertNotIn('SiLU_DDPG', DEFAULT_OUTPUT_DIR.parts)

    def test_network_forward_keeps_linear_output(self):
        critic = ReLUCriticNet([2, 3, 1], 1e-3)
        negative_input = torch.tensor([[-1.0, -1.0]])

        with torch.no_grad():
            for weights in critic.weights[:-1]:
                weights.fill_(1.0)

        output = critic(negative_input)

        self.assertEqual(output.shape, (1, 1))

    def test_complete_rejects_partial_results(self):
        with TemporaryDirectory() as directory:
            output_dir = Path(directory)
            _, _, trial_path = result_paths(0, output_dir)
            np.save(trial_path, np.ones(10, dtype=np.int64))

            self.assertFalse(complete(0, output_dir))


if __name__ == '__main__':
    unittest.main()
