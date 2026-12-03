import unittest

import torch

from PhyKAN_Util_v2 import PhyKAN_v2


class TestPhyKANForward(unittest.TestCase):
    def test_flat_single_feature_batch_matches_column_batch(self):
        lookup = [5e3, 2e4, 1e5]
        model = PhyKAN_v2([1, 1], 2, lookup, lookup)
        x = torch.tensor([-1.0, 0.0, 1.0])

        for discrete in (False, True):
            with self.subTest(discrete=discrete):
                nodes, edges = model(x, discrete=discrete, return_edges=True)
                column_nodes, column_edges = model(x[:, None], discrete=discrete, return_edges=True)
                self.assertEqual(nodes[-1].shape, (3, 1))
                self.assertEqual(edges[-1].shape, (3, 1, 1))
                torch.testing.assert_close(nodes[-1], column_nodes[-1])
                torch.testing.assert_close(edges[-1], column_edges[-1])
