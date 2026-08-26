#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov  8 12:17:04 2024

@author: ian
"""
import numpy as np
import torch
import torch.nn as nn
device='cpu'
torch.set_default_device(device)
from PhyKAN_Util import PhyKAN
    
def gen_samples(Xin, Yin, batch_size):
    indices = torch.randint(len(Xin), (batch_size,), device=device)
    Xsample = Xin[indices]
    Ysample = Yin[indices]
    return Xsample, Ysample

low_vals = np.load('LowFilterVals.npy')
high_vals = np.load('HighFilterVals.npy')

import sys
inp = int(sys.argv[1])

Netsizes = [25, 30, 35, 40]
N = Netsizes[inp%4]
nfilt = 6

Ntr = 50000
Ncheck = 1000
saved_weights = []
saved_thresholds = []
accuracies = []
Nprune = 2000


shape = [3, N, N, 6]
run = inp//4
model = PhyKAN(shape, nfilt, low_vals, high_vals, lr=1e-2)
Xdata = np.load('6a_effector_locations.npy')

idxs = np.arange(0, len(Xdata), 1, dtype='int')
np.random.seed(0)
np.random.shuffle(idxs)

shuffled_X = Xdata[idxs]


x_train, x_val, x_test = np.split(shuffled_X, [12000, 15000])


x_train = torch.from_numpy(x_train).float().to(device)
x_val = torch.from_numpy(x_val).float().to(device)

accs = np.load('Inverse Training Accuracies 2L, N='+str(N)+' run '+str(run)+'.npy')
if np.mean(accs[-10:]) > 0.002:
    for i in range(Ntr):
        Xs, Ys = gen_samples(x_train, x_train, 500)
        if i < Ntr-20000:
            loss = model.train_ik(Xs, Xs, penalty=True, lamda=1e-5)
        else:
            loss = model.train_ik(Xs, Xs, penalty=True, lamda=1e-9, discrete=True)
        if i%Ncheck == 0:
            model.sched1.step()
            print(loss)
            if i%Nprune==0 and i > 20000 and i < Ntr-20000:
                model.prune_edges(threshold=1e-3)
            with torch.no_grad():
                prediction = model.forward(x_val)[-1]
                true_loc = model.fw_kin(prediction)
            loss = model.lossfn(true_loc, x_val)
            print(loss.item())
            accuracies.append(loss.cpu().detach().numpy())
    
    
    torch.save(model, 'Inverse Kinematics Model 2L, N='+str(N)+' run '+str(run)+'.pt')
    np.save('Inverse Training Accuracies 2L, N='+str(N)+' run '+str(run)+'.npy', accuracies)
