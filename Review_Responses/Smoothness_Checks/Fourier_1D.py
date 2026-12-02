#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  1 16:59:43 2026

@author: ian
"""

import numpy as np


def fourier_smoothness_test(xin, Ncoeff, alpha, *, seed=0):
    """Evaluate a unit-variance Fourier sum. Reuse seed to keep phases fixed."""
    xin = np.asarray(xin)
    if Ncoeff < 1:
        raise ValueError("Ncoeff must be positive")
    phi_vector = np.random.default_rng(seed).uniform(0, 2*np.pi, size=Ncoeff)
    amplitudes = np.arange(1, Ncoeff+1, dtype=float)**(-alpha)
    output = np.zeros(xin.shape)
    for i in range(Ncoeff):
        output += amplitudes[i]*np.cos((xin * 2 * np.pi * (i+1)) + phi_vector[i])
    # Each harmonic contributes half its squared amplitude to the variance on [0, 1].
    output /= np.sqrt(np.sum(amplitudes**2)/2)
    return output


if __name__ == '__main__':
    import matplotlib.pyplot as plt

    Xin = np.linspace(0, 1, num=1000, endpoint=False)
    for alpha in np.linspace(1, 4):
        target_func = fourier_smoothness_test(Xin, 100, alpha)
        plt.figure()
        plt.plot(Xin, target_func)
        plt.show()
        plt.close()
