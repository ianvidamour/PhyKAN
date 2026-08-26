#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Mar 18 17:28:32 2026

@author: ian
"""

import numpy as np
import torch
from PhyKAN_Util import *
import matplotlib.pyplot as plt
import os 

accs = np.zeros((3, 8, 10))
n_pruned = np.zeros((3, 8, 10))
n_units = np.zeros((3, 8, 10))
trainables = np.zeros((3, 8, 10))
nfilts = [2,4,6]
nodes = [5, 10, 20, 30, 40, 50, 75, 100]

for i, nfilt in enumerate(nfilts):
    for j, node in enumerate(nodes):
        for k in range(10):
            try:
                accuracy = np.load(os.getcwd()+'//FMNIST/Model Accuracy Full 2L '+str(node)+'nodes, '+str(nfilt)+' filters, run '+str(k)+'.npy')
                model = torch.load(os.getcwd()+'//FMNIST/Trained FMNIST model full 2L '+str(node)+'nodes, '+str(nfilt)+' filters, run '+str(k)+'.pt', weights_only=False, map_location='cpu')
                for mask in model.edge_mask:
                    n_pruned[i,j,k] += (mask-1).abs().sum()
                accs[i,j,k] = accuracy[17:20].mean()
                trainables[i,j,k] = (794*node - n_pruned[i,j,k] + node**2)*nfilt
                n_units[i,j,k] = (794*node - n_pruned[i,j,k]*i*1.025 + node**2)
            except:
                continue
            
#%%            
Ns = [5, 10, 20, 30, 40, 50, 75, 100, 150, 200, 250, 300, 400, 500]
accs_MLP = np.zeros((14, 10))
n_units_MLP = np.zeros((14, 10))
trainables_MLP = np.zeros((14, 10))
for i, node in enumerate(Ns):
    for k in range(10): 
        accuracy = np.load(os.getcwd()+'//FMNIST/Model Accuracy MLP 2L '+str(node)+'nodes, run '+str(k)+'.npy')
        n_units_MLP[i,k] = (794*node + node**2)
        accs_MLP[i, k] = accuracy
        trainables_MLP[i, k] = ((794*node + node**2)+794+node*2)

            

plt.figure(figsize=(4,3), dpi=1200)
plt.title('2L')
plt.ylim(0.25, 0.95)
plt.semilogx(trainables[0].mean(axis=1), accs[0].mean(axis=1), marker='o', color='black', label='2 Filters/edge')
plt.fill_between(trainables[0].mean(axis=1), accs[0].mean(axis=1)-accs[0].std(axis=1), accs[0].mean(axis=1)+accs[0].std(axis=1), color='black', alpha=0.2, lw=0)
plt.semilogx(trainables[1].mean(axis=1), accs[1].mean(axis=1), marker='o', color='red', label='4 Filters/edge')
plt.fill_between(trainables[1].mean(axis=1), accs[1].mean(axis=1)-accs[1].std(axis=1), accs[1].mean(axis=1)+accs[1].std(axis=1), color='red', alpha=0.2, lw=0)
plt.semilogx(trainables[2].mean(axis=1), accs[2].mean(axis=1), marker='o', color='xkcd:crimson', label='6 Filters/edge')
plt.fill_between(trainables[2].mean(axis=1), accs[2].mean(axis=1)-accs[2].std(axis=1), accs[2].mean(axis=1)+accs[2].std(axis=1), color='xkcd:crimson', alpha=0.2, lw=0)
plt.semilogx(trainables_MLP.mean(axis=1), accs_MLP.mean(axis=1), marker='x', color='grey', label='MLP', ls=':')
plt.fill_between(trainables_MLP.mean(axis=1), accs_MLP.mean(axis=1)-accs_MLP.std(axis=1), accs_MLP.mean(axis=1)+accs_MLP.std(axis=1), color='grey', alpha=0.2, lw=0)
plt.xlabel('Trainable Parameters')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

plt.figure(figsize=(4,3), dpi=1200)
plt.title('2L')
plt.ylim(0.25, 0.95)
plt.semilogx(n_units[0].mean(axis=1), accs[0].mean(axis=1), marker='o', color='black', label='2 Filters/edge')
plt.fill_between(n_units[0].mean(axis=1), accs[0].mean(axis=1)-accs[0].std(axis=1), accs[0].mean(axis=1)+accs[0].std(axis=1), color='black', alpha=0.2, lw=0)
plt.semilogx(n_units[1].mean(axis=1), accs[1].mean(axis=1), marker='o', color='red', label='4 Filters/edge')
plt.fill_between(n_units[1].mean(axis=1), accs[1].mean(axis=1)-accs[1].std(axis=1), accs[1].mean(axis=1)+accs[1].std(axis=1), color='red', alpha=0.2, lw=0)
plt.semilogx(n_units[2].mean(axis=1), accs[2].mean(axis=1), marker='o', color='xkcd:crimson', label='6 Filters/edge')
plt.fill_between(n_units[2].mean(axis=1), accs[2].mean(axis=1)-accs[2].std(axis=1), accs[2].mean(axis=1)+accs[2].std(axis=1), color='xkcd:crimson', alpha=0.2, lw=0)
plt.semilogx(n_units_MLP.mean(axis=1), accs_MLP.mean(axis=1), marker='x', color='grey', label='MLP', ls=':')
plt.fill_between(n_units_MLP.mean(axis=1), accs_MLP.mean(axis=1)-accs_MLP.std(axis=1), accs_MLP.mean(axis=1)+accs_MLP.std(axis=1), color='grey', alpha=0.2, lw=0)
plt.xlabel('Number of Edges')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

