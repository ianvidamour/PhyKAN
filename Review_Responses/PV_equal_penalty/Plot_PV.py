#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jan 21 11:29:13 2026

@author: ian
"""

import matplotlib.pyplot as plt
import numpy as np
import argparse
from pathlib import Path

from pv_support import KAN_NETWORK_WIDTHS, MLP_NETWORK_WIDTHS


def trainables_KAN(N):
    return 5*N*18

def trainables_MLP(N):
    return N**2 + 7*N + 1


def validate_scores(name, scores, expected_widths):
    scores = np.asarray(scores)
    if scores.ndim != 2:
        raise ValueError(f'{name} must be a 2-D array')
    if scores.shape[0] != len(expected_widths):
        raise ValueError(
            f'{name} has {scores.shape[0]} width rows; '
            f'expected {len(expected_widths)}'
        )
    if scores.shape[1] == 0:
        raise ValueError(f'{name} has no run samples')
    if not np.isfinite(scores).all():
        raise ValueError(f'{name} contains non-finite values')
    return scores


def plot_scores(script_dir, show=True):
    kan_widths = np.array(KAN_NETWORK_WIDTHS)
    mlp_scores = np.load(script_dir / 'PV_MLP_scores.npy')
    mlp_widths = np.array(MLP_NETWORK_WIDTHS[:len(mlp_scores)])
    kan_scores = validate_scores(
        'PV_KAN_scores.npy',
        np.load(script_dir / 'PV_KAN_scores.npy'),
        kan_widths,
    )
    experimental_scores = validate_scores(
        'PV_Experimental_KAN_scores.npy',
        np.load(script_dir / 'PV_Experimental_KAN_scores.npy'),
        kan_widths,
    )
    mlp_scores = validate_scores(
        'PV_MLP_scores.npy',
        mlp_scores,
        mlp_widths,
    )
    trainable_kan = np.array([trainables_KAN(width) for width in kan_widths])
    trainable_mlp = np.array([trainables_MLP(width) for width in mlp_widths])

    plt.figure(dpi=150, figsize=(5.2, 3.8), layout='constrained')
    ax = plt.gca()
    ax.set_ylim(0.0, 1.0)
    plt.semilogx(
        trainable_kan,
        kan_scores.mean(axis=1),
        color='red',
        lw=2,
        marker='o',
        label='PhyKAN (-1 penalty)',
    )
    plt.fill_between(
        trainable_kan,
        kan_scores.mean(axis=1) - kan_scores.std(axis=1),
        kan_scores.mean(axis=1) + kan_scores.std(axis=1),
        color='red',
        alpha=0.2,
        lw=0,
    )
    plt.semilogx(
        trainable_kan,
        experimental_scores.mean(axis=1),
        color='xkcd:brick',
        lw=2,
        marker='o',
        label='PhyKAN hardware transfer',
    )
    plt.fill_between(
        trainable_kan,
        experimental_scores.mean(axis=1) - experimental_scores.std(axis=1),
        experimental_scores.mean(axis=1) + experimental_scores.std(axis=1),
        color='xkcd:brick',
        alpha=0.2,
        lw=0,
    )
    plt.semilogx(
        trainable_mlp,
        mlp_scores.mean(axis=1),
        color='black',
        lw=2,
        marker='o',
        label='MLP (-10 penalty)',
    )
    plt.fill_between(
        trainable_mlp,
        mlp_scores.mean(axis=1) - mlp_scores.std(axis=1),
        mlp_scores.mean(axis=1) + mlp_scores.std(axis=1),
        color='black',
        alpha=0.2,
        lw=0,
    )
    matched_kan_path = script_dir / 'PV_KAN_Matched_Penalty_scores.npy'
    if matched_kan_path.is_file():
        matched_kan_scores = validate_scores(
            'PV_KAN_Matched_Penalty_scores.npy',
            np.load(matched_kan_path),
            kan_widths,
        )
        plt.semilogx(
            trainable_kan,
            matched_kan_scores.mean(axis=1),
            color='xkcd:purple',
            lw=2,
            marker='o',
            label='PhyKAN (-10 penalty)',
        )
        plt.fill_between(
            trainable_kan,
            matched_kan_scores.mean(axis=1) - matched_kan_scores.std(axis=1),
            matched_kan_scores.mean(axis=1) + matched_kan_scores.std(axis=1),
            color='xkcd:purple',
            alpha=0.2,
            lw=0,
        )
    matched_mlp_path = script_dir / 'PV_MLP_Matched_Penalty_scores.npy'
    if matched_mlp_path.is_file():
        matched_mlp_scores = np.load(matched_mlp_path)
        matched_mlp_widths = np.array(MLP_NETWORK_WIDTHS[:len(matched_mlp_scores)])
        matched_mlp_scores = validate_scores(
            'PV_MLP_Matched_Penalty_scores.npy',
            matched_mlp_scores,
            matched_mlp_widths,
        )
        matched_trainable_mlp = np.array(
            [trainables_MLP(width) for width in matched_mlp_widths]
        )
        plt.semilogx(
            matched_trainable_mlp,
            matched_mlp_scores.mean(axis=1),
            color='xkcd:slate grey',
            lw=2,
            marker='s',
            label='MLP (-1 penalty)',
        )
        plt.fill_between(
            matched_trainable_mlp,
            matched_mlp_scores.mean(axis=1) - matched_mlp_scores.std(axis=1),
            matched_mlp_scores.mean(axis=1) + matched_mlp_scores.std(axis=1),
            color='xkcd:slate grey',
            alpha=0.2,
            lw=0,
        )
    ax.legend(
        ncol=2,
        loc='lower left',
        bbox_to_anchor=(0.0, 1.01),
        frameon=False,
        fontsize=11,
    )
    ax.set_xlabel('Trainable Parameters')
    ax.set_ylabel('Power Generation Ratio')
    ax.tick_params(labelsize=11)
    ax.xaxis.label.set_size(12)
    ax.yaxis.label.set_size(12)
    if show:
        plt.show()


def plot_minus_one_penalties(script_dir, show=True):
    kan_widths = np.array(KAN_NETWORK_WIDTHS)
    mlp_widths = np.array(MLP_NETWORK_WIDTHS)

    kan_scores = validate_scores(
        'PV_KAN_scores.npy',
        np.load(script_dir / 'PV_KAN_scores.npy'),
        kan_widths,
    )
    mlp_scores = validate_scores(
        'PV_MLP_Matched_Penalty_scores.npy',
        np.load(script_dir / 'PV_MLP_Matched_Penalty_scores.npy'),
        mlp_widths,
    )

    trainable_kan = np.array([trainables_KAN(width) for width in kan_widths])
    trainable_mlp = np.array([trainables_MLP(width) for width in mlp_widths])

    fig, ax = plt.subplots(
        dpi=150,
        figsize=(5.2, 3.8),
        layout='constrained',
    )
    ax.set_ylim(0.0, 1.0)

    kan_means = kan_scores.mean(axis=1)
    kan_stds = kan_scores.std(axis=1)
    ax.semilogx(
        trainable_kan,
        kan_means,
        color='red',
        lw=2,
        marker='o',
        label='PhyKAN',
    )
    ax.fill_between(
        trainable_kan,
        kan_means - kan_stds,
        kan_means + kan_stds,
        color='red',
        alpha=0.2,
        lw=0,
    )

    mlp_means = mlp_scores.mean(axis=1)
    mlp_stds = mlp_scores.std(axis=1)
    ax.semilogx(
        trainable_mlp,
        mlp_means,
        color='xkcd:slate grey',
        lw=2,
        marker='s',
        label='MLP',
    )
    ax.fill_between(
        trainable_mlp,
        mlp_means - mlp_stds,
        mlp_means + mlp_stds,
        color='xkcd:slate grey',
        alpha=0.2,
        lw=0,
    )

    ax.legend(frameon=False)
    ax.set_xlabel('Trainable Parameters')
    ax.set_ylabel('Power Generation Ratio')
    ax.tick_params(labelsize=11)
    ax.xaxis.label.set_size(12)
    ax.yaxis.label.set_size(12)

    if show:
        plt.show()
    return fig, ax


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--minus-one-only',
        action='store_true',
        help='plot only the PhyKAN and MLP configurations using a -1 penalty',
    )
    args = parser.parse_args()
    script_dir = Path(__file__).resolve().parent
    if args.minus_one_only:
        plot_minus_one_penalties(script_dir)
    else:
        plot_scores(script_dir)