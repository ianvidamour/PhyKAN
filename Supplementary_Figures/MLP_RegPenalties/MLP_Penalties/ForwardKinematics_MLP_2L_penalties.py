#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov  8 12:17:04 2024

@author: ian
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
device='cuda'
torch.set_default_device(device)


class Net(nn.Module):
    def __init__(self, input_dim, hidden, output_dim, lr=1e-3):
        super(Net, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, output_dim)
        self.sigmoid = nn.Sigmoid()
        self.optimiser = optim.Adam(self.parameters(), lr=lr)
        self.lossfn = nn.MSELoss()

    def forward(self, x, returnacts=False):
        h1 = self.fc1(x)
        a1 = h1.relu()
        h2 = self.fc2(a1)
        a2 = h2.relu()
        out = self.fc3(a2)
        if returnacts == False:
            return out
        else:
            return [a1, a2, out]

    def train(self, x, y, penalty=True, penalty_lambda=1e-5):
        # Zero gradients
        self.optimiser.zero_grad()
        # Forward pass
        activations = self.forward(x, returnacts=True)
        loss = self.lossfn(activations[-1], y)
        if penalty==True:
            l1_penalty = 0
            entropy_penalty = 0
            # Add on l1 penalty
            for param in self.parameters():
                l1_penalty = l1_penalty + penalty_lambda*torch.norm(param, 1)
            # Add on entropy penalty
            for activation in activations:
                entropy_penalty = entropy_penalty - penalty_lambda*((1/x.shape[0]) * activation.abs().sum(dim=0)/activation.abs().sum()).sum()*torch.log(((1/x.shape[0]) * activation.abs().sum(dim=0)/activation.abs().sum()).sum())
            loss = loss + l1_penalty + entropy_penalty
        # Backward pass
        loss.backward()
        # Step parameters
        self.optimiser.step()
        if penalty == True:
            return(loss.item(), l1_penalty.item(), entropy_penalty.item())
        else:
            return loss.item()
    
def gen_samples(Xin, Yin, batch_size):
    indices = torch.randint(len(Xin), (batch_size,), device=device)
    Xsample = Xin[indices]
    Ysample = Yin[indices]
    return Xsample, Ysample
import os


Netsizes = [5, 7, 9, 10, 12, 15, 20, 50, 100, 150, 200, 250]
for N in Netsizes:
    Ntr = 100000
    Ncheck = 1000
    saved_weights = []
    saved_thresholds = []
    accuracies = []
    
    lossfn = nn.MSELoss()
    Xdata = torch.from_numpy(np.load('Forward Kinematics Inputs.npy'))
    Ydata = torch.from_numpy(np.load('Forward Kinematics Targets.npy'))
    
    for run in range(10):
            if os.path.isfile('MLP Accuracies 2L, N='+str(N)+' run ='+str(run)+' penalties.npy'):
                print('skip')
                continue
            accuracies = []
            shape = [6, N, 3]
            model = Net(6, N, 3)
            optimiser = optim.Adam(model.parameters(), lr=1e-3)
        
            
            idxs = np.arange(0, len(Xdata), 1, dtype='int')
            np.random.shuffle(idxs)
            
            shuffled_X = Xdata[idxs]
            shuffled_Y = Ydata[idxs]
            
            x_train, x_val = np.split(shuffled_X, [5000])
            y_train, y_val = np.split(shuffled_Y, [5000])
            
            x_train = x_train.float().to(device)
            x_val = x_val.float().to(device)
            y_train = y_train.float().to(device)
            y_val = y_val.float().to(device)
            
            for i in range(Ntr):
                Xs, Ys = gen_samples(x_train, y_train, 500)
                loss = model.train(Xs, Ys)
                if i%Ncheck == 0:
                    with torch.no_grad():
                        prediction = model.forward(x_val)
                    validation_loss = lossfn(y_val, prediction)
                    print(validation_loss.item())
                accuracies.append(loss[0])
            np.save('MLP Accuracies 2L, N='+str(N)+' run ='+str(run)+' penalties.npy', accuracies)
            torch.save(model, 'Forward Kinematics MLP 2L, N='+str(N)+' run = '+str(run)+' penalties.pt')
