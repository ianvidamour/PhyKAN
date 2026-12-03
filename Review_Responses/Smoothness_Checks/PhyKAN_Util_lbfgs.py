#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Full-batch L-BFGS training for PhyKAN_v2."""

import torch

from PhyKAN_Util_v2 import PhyKAN_v2


class PhyKAN_LBFGS(PhyKAN_v2):
    """PhyKAN with a closure-based optimiser and the same forward model and loss."""

    def __init__(self, KANshape, filters_per_unit, low_pass_lookup, high_pass_lookup,
                 *, lr=1.0, lr_decay=0.99, max_iter=20, history_size=100,
                 tolerance_grad=1e-7, tolerance_change=1e-9,
                 line_search_fn='strong_wolfe', **model_options):
        super().__init__(KANshape, filters_per_unit, low_pass_lookup, high_pass_lookup,
                         lr=lr, lr_decay=lr_decay, **model_options)
        self.filter_optim = torch.optim.LBFGS(
            self.parameters(), lr=lr, max_iter=max_iter, history_size=history_size,
            tolerance_grad=tolerance_grad, tolerance_change=tolerance_change,
            line_search_fn=line_search_fn)
        self.sched1 = torch.optim.lr_scheduler.ExponentialLR(self.filter_optim, lr_decay)
        self.last_closure_evals = 0

    def train(self, Xin=None, Yin=None, penalty=True, stability_penalty=True,
              lamda=1e-4, stablam=1e-5, discrete=False):
        if isinstance(Xin, bool) or isinstance(Yin, bool) or (Xin is None and Yin is None):
            return super().train(Xin, Yin)

        self.last_closure_evals = 0
        initial_metrics = None

        def closure():
            nonlocal initial_metrics
            self.filter_optim.zero_grad()
            loss, fit_loss, penalty_loss, stability_loss = self._training_loss(
                Xin, Yin, penalty, stability_penalty, lamda, stablam, discrete)
            loss.backward()
            self.last_closure_evals += 1
            # Match the Adam interface by reporting losses before the update.
            if initial_metrics is None:
                initial_metrics = fit_loss.item(), penalty_loss.item(), stability_loss.item()
            return loss

        self.filter_optim.step(closure)
        return initial_metrics
