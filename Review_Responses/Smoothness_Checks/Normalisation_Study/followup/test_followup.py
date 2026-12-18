"""Synthetic checks of pairing, frozen statistics and inference on the study grid."""
from itertools import product
import unittest

import numpy as np
import pandas as pd
import torch

from Normalisation_Study.followup.analyse import (
    CASE, JOBS, KINDS, LAYOUTS, NOISE, SEEDS, bootstrap, choose, deployment)
from Normalisation_Study.run import Primary
from Generalisation_Study.study import design


class TestFollowup(unittest.TestCase):
    def test_cases(self):
        cases = list(dict.fromkeys(job[:2] for job in JOBS))
        self.assertEqual(cases, list(product(SEEDS, KINDS)))
        self.assertEqual(len(JOBS), len(cases)*len(NOISE))
        for seed in SEEDS:
            for region, x in design(seed, 'quadrant', 256, 5).items():
                self.assertTrue(((x[:,:2] >= .5).all(1) == (region == 'missing')).all())

    def test_starts_and_inference(self):
        x = design(500, 'quadrant', 256, 5)
        for name in LAYOUTS:
            ref = Primary(500, 0, 'original', name)
            for treatment in ('hidden', 'input_and_hidden'):
                model = Primary(500, 0, treatment, name)
                torch.testing.assert_close(model.state_dict(), ref.state_dict())
                _, stats, _ = model(x['train'])
                pred = model(x['missing'], stats)[0]
                torch.testing.assert_close(model(x['missing'][:1], stats)[0], pred[:1])

    def test_validation_only(self):
        # Tied checkpoints select the earlier one. Tied treatments select original.
        rows = []
        for seed, variant, step in product(SEEDS, ('original','hidden'), (8000,500)):
            loss = .5 if seed % 2 and variant == 'hidden' else 1.
            rows.append(['4:5/10','add',0.,seed,0,variant,step,loss,2. if variant=='hidden' else 1.])
        data = pd.DataFrame(rows, columns=CASE+['variant','steps','validation','missing'])
        best = choose(data)
        rule = best[best.variant == 'validation_rule']
        self.assertTrue(rule.steps.eq(500).all())
        self.assertTrue((rule.choice.eq('hidden') == (rule.seed%2 == 1)).all())
        metrics = deployment(best).set_index('reference')
        self.assertAlmostEqual(metrics.loc['original','ratio'], 1/np.sqrt(2))
        self.assertAlmostEqual(metrics.loc['hidden','ratio'], np.sqrt(2))

    def test_bootstrap(self):
        logs = np.linspace(.1, 1., len(SEEDS))
        data = pd.DataFrame([logs,-logs], columns=SEEDS)
        results = bootstrap(data, simultaneous=True)
        draws = np.random.default_rng(557).choice(logs, (20000,len(SEEDS)))
        limits = np.exp(np.quantile(draws.mean(1), [.025,.975]))
        np.testing.assert_allclose(results.loc[0,['lower','upper']].astype(float), limits)
        self.assertAlmostEqual(results.band_low[0]*results.band_high[1], 1.)
        self.assertEqual(results.evidence.tolist(), ['helps','hurts'])
