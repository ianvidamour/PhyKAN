import unittest

import numpy as np
import torch

from PhyKAN_Util_actorcritic import PhyKAN_actor, PhyKAN_critic


class TestPhyKANNumerics(unittest.TestCase):
    def test_large_negative_actor_action_has_finite_critic_backward_pass(self):
        lookup = np.ones(2)
        critic = PhyKAN_critic([5, 20, 20, 1], 6, lookup, lookup)
        actor = PhyKAN_actor([4, 20, 20, 1], 6, lookup, lookup, load_model=critic)
        with torch.no_grad():
            # Aligned negative gains can saturate the critic's action input.
            actor.filter_params[-1][..., 0] = -3
            actor.filter_params[-1][..., 1] = 3
            actor.filter_params[-1][..., 2] = -3

        inputs = torch.zeros((1, 4), dtype=torch.float32)
        self.assertLess(actor(inputs)[-1].item(), -45)
        actor.train_actor_critic(inputs)

        for params in actor.filter_params:
            self.assertTrue(torch.isfinite(params.grad).all())
            self.assertTrue(torch.isfinite(params).all())


if __name__ == '__main__':
    unittest.main()
