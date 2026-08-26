#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep  9 12:13:57 2025

@author: ian
"""


import numpy as np
import torch
import torch.nn as nn
import torchvision.datasets as datasets
import os
from PhyKAN_Util_BN import PhyKAN

device = 'cuda'
torch.set_default_device(device)
torch.set_default_dtype(torch.float32)

train_data = datasets.FashionMNIST(train=True, download=True, root=os.getcwd())
test_data = datasets.FashionMNIST(train=False, download=True, root=os.getcwd())

train_inputs = train_data.train_data.reshape(60000, 784)/255
train_labels = train_data.train_labels

test_inputs = test_data.train_data.reshape(10000, 784)/255
test_labels = test_data.train_labels

train_targets = torch.zeros((60000,10))
test_targets = torch.zeros((10000,10))

low_vals = np.load('LowFilterVals.npy')
high_vals = np.load('HighFilterVals.npy')

for i in range(60000):
    train_targets[i, train_labels[i]] = 1
    if i < 10000:
        test_targets[i, test_labels[i]] = 1
        
train_inputs = train_inputs.to(device)
train_labels = train_targets.to(device)
test_inputs = test_inputs.to(device)
test_labels = test_targets.to(device)



node = 10
nfilt = 6
shape = [784, 20, 10]
    
model = PhyKAN(shape, nfilt, low_vals, high_vals, thresholding=False)
torch.autograd.set_detect_anomaly(False)
def gen_samples(Xin, Yin, batch_size):
    indices = torch.randint(len(Xin), (batch_size,), device=device)
    Xsample = Xin[indices]
    Ysample = Yin[indices]
    return Xsample, Ysample
accuracies = np.zeros((100))
for i in range(100000):
    Xs, Ys = gen_samples(train_inputs, train_labels, 50)
    loss = model.train(Xs, Ys, penalty=True, stability_penalty=False, lamda=1e-5)
    if i%1000 == 0:
        #model.sched1.step()
        print(loss)
        with torch.no_grad():
            prediction = model.forward(test_inputs[:1000])[-1]
        correct = 0
        for k in range(1000):
            if torch.argmax(prediction[k])==torch.argmax(test_labels[k]):
                correct +=1
        accuracy = correct/1000
        print('Accuracy: ', accuracy)
        accuracies[int(i/1000)] = accuracy
torch.save(model, 'Trained FMNIST model full '+str(node)+'nodes, '+str(nfilt)+' filters.pt')
np.save('Model Accuracy Full '+str(node)+'nodes, '+str(nfilt)+' filters.npy', accuracy)

