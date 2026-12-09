#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  1 16:59:43 2026

@author: ian
"""

import numpy as np


def fourier_smoothness_test(xin, Ncoeff, alpha, *, seed=0):
    """Evaluate a unit-variance additive Fourier sum for (dimensions, points).

    Reuse seed to keep phases fixed.
    """
    input_points = np.asarray(xin)
    if input_points.ndim != 2 or input_points.shape[0] < 1:
        raise ValueError("xin must have shape (dimensions, points) with at least one dimension")
    if Ncoeff < 1:
        raise ValueError("Ncoeff must be positive")

    dimensions, point_count = input_points.shape
    phase_angles = np.random.default_rng(seed).uniform(
        0, 2*np.pi, size=(dimensions, Ncoeff)
    )
    harmonic_numbers = np.arange(1, Ncoeff+1, dtype=float)
    amplitudes = harmonic_numbers**(-alpha)
    target_values = np.zeros(point_count)

    for dimension in range(dimensions):
        for harmonic_index in range(Ncoeff):
            target_values += (
                amplitudes[harmonic_index]
                * np.cos(
                    input_points[dimension, :] * 2 * np.pi * (harmonic_index + 1)
                    + phase_angles[dimension, harmonic_index]
                )
            )

    # The variances of the coordinate sums add over the unit cube.
    target_values /= np.sqrt(dimensions*np.sum(amplitudes**2)/2)
    return target_values


if __name__ == '__main__':
    import matplotlib.pyplot as plt

    Ndim = 2
    Ncoeff = 100
    Npoints = 2*Ncoeff+1
    Xbase = np.linspace(0, 1, num=Npoints, endpoint=False)
    grid = np.meshgrid(*([Xbase]*Ndim), indexing='ij')
    Xin = np.array([axis.flatten(order='F') for axis in grid])

    for alpha in np.linspace(1, 4):
        target_func = fourier_smoothness_test(Xin, Ncoeff, alpha)
        plt.figure()
        # Each row varies the first coordinate and fixes the others.
        for line in target_func.reshape(-1, Npoints):
            plt.plot(Xbase, line)
        plt.show()
        plt.close()
