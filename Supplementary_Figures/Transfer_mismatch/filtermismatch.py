#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Mar 19 13:20:36 2026

@author: ian
"""

import numpy as np
import matplotlib.pyplot as plt

errors = np.load('Filter Mismatch Errors.npy')
errors = errors[errors<0.9] # A couple of transfers failed completely, leaving large errors, this removes them from the plot

plt.figure(figsize=(4,3), dpi=1200)
bins = 200
hist, bins = np.histogram(errors, bins=bins)
logbins = np.logspace(np.log10(bins[0]),np.log10(bins[-1]),len(bins))
plt.xscale('log')
plt.hist(errors, bins=logbins, color='tab:red')
plt.xlabel('Edge Mismatch MSE')
plt.ylabel('Frequency')
# plt.xlim(5e-5, 0.1)
plt.show()

plt.figure(figsize=(4,3), dpi=1200)
bins = 200
hist, bins = np.histogram(errors, bins=bins)
logbins = np.logspace(np.log10(bins[0]),np.log10(bins[-1]),len(bins))
plt.xscale('log')
plt.hist(errors, bins=logbins, cumulative=True, density=True, color='tab:red')
plt.xlabel('Edge Mismatch MSE')
plt.ylabel('Cumulative Probability')
plt.axhline(0.5, ls='--', color='grey', lw=1)
plt.axvline(0.00000158, ls='--', color='grey', lw=1)
plt.axhline(0.9, ls='--', color='black', lw=1)
plt.axvline(0.000081, ls='--', color='black', lw=1)
plt.yticks(ticks=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
# plt.xlim(5e-5, 0.1)
plt.show()

