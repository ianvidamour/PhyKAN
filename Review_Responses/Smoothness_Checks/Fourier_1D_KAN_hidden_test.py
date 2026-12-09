#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Benchmark a [1, 1, 1] PhyKAN with the same total filter budgets as the single edge."""

from functools import partial
import torch

from Fourier_1D_KAN_test import fit_run, parse_args, run_test
from Fourier_result_paths import REVIEW_RESPONSES_ROOT, result_directory


if __name__ == '__main__':
    output_dir = result_directory(REVIEW_RESPONSES_ROOT, 'Fourier_1D_KAN_hidden_results_12x10')
    args = parse_args(__doc__, output_dir, layers=2,
                      size_help='Total filter counts, divided equally across the two edges')
    torch.set_num_threads(1)
    run_test(args, fit_worker=partial(fit_run, layers=2), size_label='Total filters across both edges',
             model_name='[1, 1, 1] PhyKAN', metadata={'layers': '2'})
