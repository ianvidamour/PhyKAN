#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul 30 16:08:40 2025

@author: ian
"""

import numpy as np
import matplotlib.pyplot as plt
import os
Ns = [3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25]
from scipy.interpolate import make_interp_spline, BSpline




best_accs_KAN = []
best_stds_KAN = []
def exponential_average(signal, tau, dt=1):
   exp_avg = np.zeros_like(signal)
   alpha=dt/tau 
   for i in range(1, len(signal)):
       exp_avg[i] = (1-alpha)*exp_avg[i-1] + alpha* signal[i] 
   return exp_avg
folder = os.getcwd()+'/HPC_data/'
for layers in range(2):
    for N in Ns:
        if layers ==0:
            shape=[4,N,2]
        else:
            shape=[4, N, N, 2]
        try:
            tl = np.load(folder+'Trial Lengths, CartPole KANshape = '+str(shape[:])+'.npy')
            mas = np.zeros_like(tl)
            for trial in range(10):
                mas[trial] = exponential_average(tl[trial], 10)
            acs = np.amax(mas, axis=1)
            stds = acs.std()
            plt.figure(figsize=(6,4), dpi=600)
            plt.ylim(-5,505)
            plt.title('KAN Shape: '+str(shape[:]))
            plt.plot(tl.mean(axis=0), alpha=0.5)
            plt.plot(mas.mean(axis=0), color='tab:blue')
            plt.xlabel('Episodes')
            plt.ylabel('Trial Length')
            plt.show()
            best_accs_KAN.append(acs.mean())
            best_stds_KAN.append(stds)
        except:
            continue
    
np.save('KAN best accs.npy', best_accs_KAN)
    
shapes_MLP = [[4, 10, 2], [4, 10, 10, 2], [4, 20, 2], [4, 20, 20, 2], [4, 30, 2], [4, 30, 30, 2], [4, 40, 2], [4, 40, 40, 2], [4, 50, 2], [4, 50, 50, 2], [4, 75, 2], [4, 75, 75, 2], [4, 100, 2], [4, 100, 100, 2], [4, 150, 2], [4, 150, 150, 2], [4, 200, 2], [4, 200, 200, 2]]
folder = os.getcwd()+'/MLP_data/'
best_accs_MLP = []
best_stds_MLP = []
for shape in shapes_MLP:
    tl = np.load(folder+'Trial Lengths, CartPole Sigmoid MLP shape = '+str(shape[:])+' run.npy')
    mas = np.zeros_like(tl)
    for trial in range(10):
        mas[trial] = exponential_average(tl[trial], 10)
    acs = np.amax(mas, axis=1)
    stds = acs.std()
    plt.figure(figsize=(6,4), dpi=600)
    plt.ylim(-5,505)
    plt.title('MLP Shape: '+str(shape[:]))
    plt.plot(tl.mean(axis=0), alpha=0.5)
    plt.plot(mas.mean(axis=0), color='tab:blue')
    plt.xlabel('Episodes')
    plt.ylabel('Trial Length')
    plt.show()
    best_accs_MLP.append(acs.mean())
    best_stds_MLP.append(stds)
np.save('MLP best accs.npy', best_accs_MLP)
    
#%%
shape = [4, 10, 2]
folder = os.getcwd()+'/HPC_data/'
tl_KAN = np.load(folder+'Trial Lengths, CartPole KANshape = '+str(shape[:])+'.npy')
ma_KAN = exponential_average(tl_KAN.mean(axis=0), 30)

shape = [4, 30, 30, 2]
folder = os.getcwd()+'/MLP_data/'
tl_MLP = np.load(folder+'Trial Lengths, CartPole Sigmoid MLP shape = '+str(shape[:])+' run.npy')
ma_MLP = exponential_average(tl_MLP.mean(axis=0), 30)
stds_KAN = exponential_average(tl_KAN.std(axis=0)*0.5, 30)
stds_MLP = exponential_average(tl_MLP.std(axis=0)*0.5, 30)
plt.figure(figsize=(4, 3), dpi=1200)
plt.ylim(-5,505)
plt.fill_between(np.arange(0, 1000, 1), ma_KAN-stds_KAN, ma_KAN+stds_KAN, alpha=0.5, color='red', lw=0)
plt.plot(ma_KAN, color='red', label='KAN [4, 10, 2]')
plt.fill_between(np.arange(0, 1000, 1), ma_MLP-stds_MLP, ma_MLP+stds_MLP, alpha=0.5, color='black', lw=0)
plt.plot(ma_MLP, color='black', label='MLP [4, 30, 30, 2]')

plt.xlabel('Episodes')
plt.ylabel('Trial Length')
plt.legend(frameon=False)
plt.show()


def trainables_KAN_1l(shape):
    return 6*(shape[0]*shape[1]+shape[1]*shape[2])

def trainables_KAN_2l(shape):
    return 6*(shape[0]*shape[1]+shape[1]*shape[2]+shape[2]*shape[3])

def trainables_MLP_1l(shape):
    return shape[0]*shape[1]+shape[1]*shape[2] + shape[0]+shape[1]+shape[2]

def trainables_MLP_2l(shape):
    return shape[0]*shape[1]+shape[1]*shape[2]+shape[2]*shape[3] + shape[0]+shape[1]+shape[2]+shape[3]
#%%
lengths_1l_kan = []
stds_1l_kan = []
lengths_2l_kan = []
stds_2l_kan = []
lengths_1l_mlp = []
stds_1l_mlp = []
lengths_2l_mlp = []
stds_2l_mlp = []

trainables_1l_kan = []
trainables_2l_kan = []
trainables_1l_mlp = []
trainables_2l_mlp = []

for layers in range(2):
    for i, N in enumerate(Ns):
        if layers ==0:
            shape=[4,N,2]
        else:
            shape=[4, N, N, 2]
        if layers==0:
            lengths_1l_kan.append(best_accs_KAN[i])
            stds_1l_kan.append(best_stds_KAN[i])
            trainables_1l_kan.append(trainables_KAN_1l(shape))
        else:
            try:
                lengths_2l_kan.append(best_accs_KAN[i+len(Ns)])
                stds_2l_kan.append(best_stds_KAN[i+len(Ns)])
                trainables_2l_kan.append(trainables_KAN_2l(shape))
            except:
                continue
        
for i, shape in enumerate(shapes_MLP):
    if i%2==0:
        lengths_1l_mlp.append(best_accs_MLP[i])
        trainables_1l_mlp.append(trainables_MLP_1l(shape))
        stds_1l_mlp.append(best_stds_MLP[i])
    else:
        lengths_2l_mlp.append(best_accs_MLP[i])
        trainables_2l_mlp.append(trainables_MLP_2l(shape))
        stds_2l_mlp.append(best_stds_MLP[i])
        
trainables_1l_kan = np.array(trainables_1l_kan)        
lengths_1l_kan = np.array(lengths_1l_kan)
stds_1l_kan = np.array(stds_1l_kan)
smooth_stds = make_interp_spline(trainables_1l_kan, stds_1l_kan, k=1)
smooth_means = make_interp_spline(trainables_1l_kan, lengths_1l_kan, k=1)
xbase_1lk = np.logspace(np.log10(trainables_1l_kan.min()), np.log10(trainables_1l_kan.max()), 200)
smooth_1lk_stds = smooth_stds(xbase_1lk)
smooth_1lk_means = smooth_means(xbase_1lk)

trainables_2l_kan = np.array(trainables_2l_kan)    
lengths_2l_kan = np.array(lengths_2l_kan)
stds_2l_kan = np.array(stds_2l_kan)
smooth_stds = make_interp_spline(trainables_2l_kan, stds_2l_kan, k=1)
smooth_means = make_interp_spline(trainables_2l_kan, lengths_2l_kan, k=1)
xbase_2lk = np.logspace(np.log10(trainables_2l_kan.min()), np.log10(trainables_2l_kan.max()), 200)
smooth_2lk_stds = smooth_stds(xbase_2lk)
smooth_2lk_means = smooth_means(xbase_2lk)

trainables_1l_mlp = np.array(trainables_1l_mlp)    
lengths_1l_mlp = np.array(lengths_1l_mlp)
stds_1l_mlp = np.array(stds_1l_mlp)
smooth_stds = make_interp_spline(trainables_1l_mlp, stds_1l_mlp, k=1)
smooth_means = make_interp_spline(trainables_1l_mlp, lengths_1l_mlp, k=1)
xbase_1lm = np.logspace(np.log10(trainables_1l_mlp.min()), np.log10(trainables_1l_mlp.max()), 200)
smooth_1lm_stds = smooth_stds(xbase_1lm)
smooth_1lm_means = smooth_means(xbase_1lm)

trainables_2l_mlp = np.array(trainables_2l_mlp)  
lengths_2l_mlp = np.array(lengths_2l_mlp)
stds_2l_mlp = np.array(stds_2l_mlp)
smooth_stds = make_interp_spline(trainables_2l_mlp, stds_2l_mlp, k=1)
smooth_means = make_interp_spline(trainables_2l_mlp, lengths_2l_mlp, k=1)
xbase_2lm = np.logspace(np.log10(trainables_2l_mlp.min()), np.log10(trainables_2l_mlp.max()), 200)
smooth_2lm_stds = smooth_stds(xbase_2lm)
smooth_2lm_means = smooth_means(xbase_2lm)

plt.figure(figsize=(4, 3), dpi=1200)
plt.ylim(345, 515)
plt.title('1 Hidden Layer')
plt.semilogx(trainables_1l_kan, lengths_1l_kan, color='red', marker='.', label='KAN', lw=2, ms=12)
plt.fill_between(xbase_1lk, smooth_1lk_means-smooth_1lk_stds, smooth_1lk_means+smooth_1lk_stds, color='red', alpha=0.2, interpolate=True, lw=0)
plt.semilogx(trainables_1l_mlp, lengths_1l_mlp, color='black', marker='.', label='MLP', lw=2, ms=12)
plt.fill_between(xbase_1lm, smooth_1lm_means-smooth_1lm_stds, smooth_1lm_means+smooth_1lm_stds, color='black', alpha=0.2, lw=0)
plt.xlabel('Trainable Parameters')
plt.ylabel('Peak Total Reward')
plt.legend(frameon=False, loc='lower right')
plt.show()

plt.figure(figsize=(4, 3), dpi=1200)
plt.ylim(345,515)
plt.title('2 Hidden Layers')
plt.semilogx(trainables_2l_kan, lengths_2l_kan, color='red', marker='.', label='KAN', lw=2, ms=12)
plt.fill_between(xbase_2lk, smooth_2lk_means-smooth_2lk_stds, smooth_2lk_means+smooth_2lk_stds, color='red', alpha=0.2, interpolate=True, lw=0)
plt.semilogx(trainables_2l_mlp, lengths_2l_mlp, color='black', marker='.', label='MLP', lw=2, ms=12)
plt.fill_between(xbase_2lm, smooth_2lm_means-smooth_2lm_stds, smooth_2lm_means+smooth_2lm_stds, color='black', alpha=0.2, lw=0)
plt.xlabel('Trainable Parameters')
plt.ylabel('Peak Total Reward')
plt.legend(frameon=False, loc='lower right')
plt.show()