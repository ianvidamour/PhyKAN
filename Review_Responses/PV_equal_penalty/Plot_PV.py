#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jan 21 11:29:13 2026

@author: ian
"""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from pv_support import KAN_NETWORK_WIDTHS, MLP_NETWORK_WIDTHS


def trainables_KAN(N):
    return 5*N*18

def trainables_MLP(N):
    return N**2 + 7*N + 1

def plot_scores(script_dir, show=True):
    kan_widths = np.array(KAN_NETWORK_WIDTHS)
    mlp_widths = np.array(MLP_NETWORK_WIDTHS[:12])
    kan_scores = np.load(script_dir / 'PV_KAN_scores.npy')
    experimental_scores = np.load(script_dir / 'PV_Experimental_KAN_scores.npy')
    mlp_scores = np.load(script_dir / 'PV_MLP_scores.npy')[:len(mlp_widths)]
    trainable_kan = np.array([trainables_KAN(width) for width in kan_widths])
    trainable_mlp = np.array([trainables_MLP(width) for width in mlp_widths])

    plt.figure(dpi=800, figsize=(4, 3))
    plt.semilogx(
        trainable_kan,
        kan_scores.mean(axis=1),
        color='red',
        lw=2,
        marker='o',
        label='PhyKAN (sim)',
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
        label='PhyKAN (exp)',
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
        label='MLP',
    )
    plt.fill_between(
        trainable_mlp,
        mlp_scores.mean(axis=1) - mlp_scores.std(axis=1),
        mlp_scores.mean(axis=1) + mlp_scores.std(axis=1),
        color='black',
        alpha=0.2,
        lw=0,
    )
    plt.legend()
    plt.xlabel('Trainable Parameters')
    plt.ylabel('Power Generation Ratio')
    if show:
        plt.show()


if __name__ == '__main__':
    plot_scores(Path(__file__).resolve().parent)