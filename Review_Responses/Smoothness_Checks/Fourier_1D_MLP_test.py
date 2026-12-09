#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Measure in-sample Fourier approximation error with one MLP unit per PhyKAN filter."""

from functools import partial
import numpy as np
import torch
from torch import nn

from Fourier_1D_KAN_test import fourier_data, parse_args, run_test
from Fourier_result_paths import REVIEW_RESPONSES_ROOT, result_directory


ACTIVATIONS = {'silu': nn.SiLU, 'relu': nn.ReLU, 'sigmoid': nn.Sigmoid}
ACTIVATION_LABELS = {'silu': 'SiLU', 'relu': 'ReLU', 'sigmoid': 'sigmoid'}


def make_mlp(width, seed, activation='silu', *, dimensions=1):
    torch.manual_seed(seed)
    # Each unit has one weight per input, a hidden bias and an output weight.
    return nn.Sequential(nn.Linear(dimensions, width), ACTIVATIONS[activation](),
                         nn.Linear(width, 1, bias=False))


def fit_at_steps(model, Xin, Yin, checkpoints, lr):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    lossfn = nn.MSELoss()
    previous_step = 0
    for step in checkpoints:
        for _ in range(previous_step, step):
            optimizer.zero_grad()
            lossfn(model(Xin), Yin).backward()
            optimizer.step()
        previous_step = step

        with torch.no_grad():
            mse = lossfn(model(Xin), Yin).item()
        yield step, mse


def fit_run(job, *, activation='silu'):
    alpha, width, seed, lr, checkpoints = job
    Xin, Yin = fourier_data(alpha, seed)
    model = make_mlp(width, seed, activation)
    scores = {}
    for step, mse in fit_at_steps(model, Xin, Yin, checkpoints, lr):
        if not np.isfinite(mse):
            raise RuntimeError(f'Non-finite MSE for alpha={alpha:g}, width={width}, '
                               f'seed={seed}, step={step}')
        scores[alpha, width, seed, step] = mse
    return scores


def add_activation_option(parser):
    parser.add_argument('--activation', type=str.lower, choices=ACTIVATIONS, default='silu',
                        help='Hidden-layer activation')


if __name__ == '__main__':
    args = parse_args(__doc__, None, size_column='width',
                      size_help='Hidden units to try, matching the PhyKAN filter counts',
                      configure_parser=add_activation_option)
    activation = args.activation
    if args.output_dir is None:
        suffix = '' if activation == 'silu' else f'_{activation}'
        args.output_dir = result_directory(
            REVIEW_RESPONSES_ROOT, f'Fourier_1D_MLP{suffix}_results_12x12')
    label = ACTIVATION_LABELS[activation]
    # Existing MLP run CSVs were produced with SiLU before activation was selectable.
    metadata = {} if activation == 'silu' else {'activation': activation}
    torch.set_num_threads(1)
    run_test(args, fit_worker=partial(fit_run, activation=activation), size_column='width',
             size_label=f'{label} hidden units', model_name=f'Single-hidden-layer {label} MLP',
             metadata=metadata)
