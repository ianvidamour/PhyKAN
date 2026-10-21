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


Noise_ks = [0.1, 0.05, 0.01]
Netsizes = [2, 3, 4, 5, 7, 9, 10, 12, 15, 20]
N = Netsizes[inp%10]
run = (inp%100)//10
noise_k = Noise_ks[inp//100]
nfilt = 6

Ntr = 100000
Ncheck = 1000
saved_weights = []
saved_thresholds = []
accuracies = []
Nprune = 2000

Xdata = np.load('PreNoise_6a_joint_angles_noise_k='+str(noise_k)+'.npy')
Ydata = np.load('Noised_6a_effector_locations_noise_k='+str(noise_k)+'.npy')

Xin, x_test  = np.split(Xdata, [15000])
Yin, y_test  = np.split(Ydata, [15000])
idxs = np.arange(0, len(Xin), 1, dtype='int')
np.random.seed(run)
np.random.shuffle(idxs)
shuffled_X = Xin[idxs]
shuffled_Y = Yin[idxs]

x_train, x_val = np.split(shuffled_X, [12000])
x_train = torch.from_numpy(x_train).float().to(device)
x_val = torch.from_numpy(x_val).float().to(device)

y_train, y_val = np.split(shuffled_Y, [12000])
y_train = torch.from_numpy(y_train).float().to(device)
y_val = torch.from_numpy(y_val).float().to(device)

shape = [6, N, 3]
model = PhyKAN(shape, nfilt, low_vals, high_vals, lr=1e-2)

import os

if os.path.isfile('Noised Forward Kinematics Model NoStabPen 1L, N='+str(N)+' run '+str(run)+', noise_k='+str(noise_k)+'.pt'):
    print('Completed Successfully')
else:
    for i in range(Ntr):
        Xs, Ys = gen_samples(x_train, y_train, 500)
        if i < Ntr-20000:
            loss = model.train(Xs, Ys, penalty=True, lamda=1e-5, input_sigmoid=False, stability_penalty=False)
        else:
            loss = model.train(Xs, Ys, penalty=True, lamda=1e-5, discrete=True, input_sigmoid=False, stability_penalty=False)
        if i % Ncheck == 0:
            model.sched1.step()
            print(loss)
            with torch.no_grad():
                prediction = model.forward(x_val, input_sigmoid=False)[-1]
            loss = model.lossfn(y_val, prediction)
            print(loss.item())
            accuracies.append(loss.cpu().detach().numpy())
    
    
    torch.save(model, 'Noised Forward Kinematics Model NoStabPen 1L, N='+str(N)+' run '+str(run)+', noise_k='+str(noise_k)+'.pt')
    np.save('Noised Training Accuracies 1L, NoStabPen, N='+str(N)+' run '+str(run)+', noise_k='+str(noise_k)+'.npy', accuracies)
