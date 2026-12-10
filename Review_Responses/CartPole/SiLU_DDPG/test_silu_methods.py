import unittest
from pathlib import Path

import numpy as np

from NN_CartPole_continuous_HPC import (
    MAX_EPISODE_STEPS,
    NETWORK_WIDTHS,
    job_setting,
    result_paths,
    state_normalisation,
)


class TestSiLUMethods(unittest.TestCase):
    def test_state_normalisation_matches_physical_scale_order(self):
        state = np.array([2.4, -3.0, 0.209, 2.5])

        np.testing.assert_allclose(
            state_normalisation(state),
            [1.0, -1.0, 0.5, 0.5],
        )

    def test_job_mapping_crosses_network_width_boundary(self):
        self.assertEqual(job_setting(0), (20, 0))
        self.assertEqual(job_setting(len(NETWORK_WIDTHS) - 1), (250, 0))
        self.assertEqual(job_setting(len(NETWORK_WIDTHS)), (20, 1))

    def test_result_names_preserve_existing_convention(self):
        paths = result_paths(0, Path('/tmp/results'))

        self.assertEqual(
            paths[0].name,
            'MLP Actor Network, CartPole Continous, N=20, Run=0.pt',
        )
        self.assertEqual(
            paths[1].name,
            'MLP Critic Network, CartPole Continous, N=20, Run=0.pt',
        )
        self.assertEqual(
            paths[2].name,
            'MLP Trial Lengths, CartPole Continous, N=20, Run=0.npy',
        )

    def test_episode_cap_is_five_hundred_steps(self):
        self.assertEqual(1 + len(range(1, MAX_EPISODE_STEPS)), 500)


if __name__ == '__main__':
    unittest.main()
