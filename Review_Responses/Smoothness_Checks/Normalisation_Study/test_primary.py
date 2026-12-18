"""CPU checks against the walkthrough model and the supplied equations."""
from itertools import product
import unittest

import torch

from Normalisation_Study.run import Primary, VARIANTS, GAMMA, T


class TestPrimary(unittest.TestCase):
    def test_predictions_and_gradients(self):
        x = torch.rand(256, 5, generator=torch.Generator().manual_seed(18))
        for variant, name in product(VARIANTS, ('10/20', '2:5/10', '10:1/2')):
            with self.subTest(variant=variant, name=name):
                model = Primary(101, 2, variant, name)
                base = model.base
                pred, stats, u = model(x)
                if variant == 'original':
                    expected = base(x)[-1].flatten()
                else:
                    inputs = torch.sigmoid(x/.5) if variant == 'input_and_hidden' else x
                    z = base(inputs)[0]
                    mean, var = z.mean(0), z.var(0, unbiased=False)
                    torch.testing.assert_close(stats, (mean, var))
                    hidden = torch.sigmoid(GAMMA*(z-mean)/torch.sqrt(var+1e-5)/.5)
                    expected = base.band_pass_continuous(
                        hidden, base.filter_params[1], base.edge_mask_1)[1].flatten()
                    self.assertLessEqual((u.abs()>T).float().mean(0).max().item(), .05)
                torch.testing.assert_close(pred, expected)
                grads = torch.autograd.grad(pred.square().mean(), tuple(model.parameters()))
                reference = torch.autograd.grad(expected.square().mean(), tuple(model.parameters()))
                torch.testing.assert_close(grads, reference)

    def test_inference(self):
        x = torch.rand(256, 5, generator=torch.Generator().manual_seed(102))
        for variant, name in product(VARIANTS, ('10/20', '2:5/10', '10:1/2')):
            model = Primary(100, 0, variant, name)
            _, stats, _ = model(x[:128])
            self.assertFalse(any(t.requires_grad for t in stats))
            batch = model(x[128:], stats)[0]
            torch.testing.assert_close(batch[:1], model(x[128:129], stats)[0])
            if variant != 'original':
                self.assertFalse(torch.allclose(batch[:1], model(x[128:129])[0][:1]))
                self.assertTrue(torch.isfinite(model(x[:1])[0]).all())
