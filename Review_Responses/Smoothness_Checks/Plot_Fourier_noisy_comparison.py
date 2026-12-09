#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plot clean held-out Fourier predictions after noisy-target training."""

import argparse
import csv
from pathlib import Path

import numpy as np

from Fourier_result_paths import NOISY_TARGET_RESULTS, REVIEW_RESPONSES_ROOT, result_directory
from Plot_Fourier_KAN_MLP_comparison import plot_1d, plot_nd


def load_summary(path):
    scores = {}
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            dim = int(row['dimensions'])
            key = (dim, int(row['nominal_parameters']), float(row['alpha']), row['model'])
            result = (int(row['trainable_parameters']), int(row['n_seeds']),
                      float(row['clean_test_mse_median']), float(row['clean_test_mse_mean']))
            if key in scores or result[1] != (10 if dim == 1 else 3) or not np.isfinite(result).all():
                raise ValueError(f'Invalid or incomplete comparison data for {key}.')
            scores[key] = result
    return scores


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, nargs='?',
                        default=result_directory(REVIEW_RESPONSES_ROOT, NOISY_TARGET_RESULTS))
    args = parser.parse_args()
    scores = load_summary(args.directory / 'summary.csv')
    plot_1d(args.directory, scores, noisy=True)
    plot_nd(args.directory, scores, noisy=True)
    print(f'Plotted clean test error for {len(scores):,} configurations.')
