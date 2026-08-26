#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul 30 16:08:40 2025

@author: ian
"""

import numpy as np
import matplotlib.pyplot as plt

shapes = [[4, 3, 2], [4, 3, 3, 2], [4, 5, 2], [4, 5, 5, 2], [4, 7, 2], [4, 7, 7, 2], [4, 10, 2], [4, 10, 10, 2]]

def exponential_average(signal, tau, dt=1):
   exp_avg = np.zeros_like(signal)
   alpha=dt/tau 
   for i in range(1, len(signal)):
       exp_avg[i] = (1-alpha)*exp_avg[i-1] + alpha* signal[i] 
   return exp_avg

for shape in shapes:
    tl = np.load('Trial Lengths, CartPole KANshape = '+str(shape[:])+'.npy')
    ma = exponential_average(tl.mean(axis=0), 20)
    plt.figure(figsize=(6,4), dpi=1200)
    plt.ylim(-5,505)
    plt.title('KAN Shape: '+str(shape[:]))
    plt.plot(tl.mean(axis=0), alpha=0.5)
    plt.plot(ma, color='tab:blue')
    plt.xlabel('Episodes')
    plt.ylabel('Trial Length')
    plt.show()