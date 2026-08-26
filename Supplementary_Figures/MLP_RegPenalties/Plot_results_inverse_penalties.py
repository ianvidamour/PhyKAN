#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jul 22 13:26:58 2025

@author: ian
"""
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

Netsizes = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 18, 20]
masked_edges = np.zeros((14, 10))
accuracies_out = np.zeros((14, 10))
parameters_out = np.zeros((14, 10))
exp_out_1l = np.zeros((14, 10))



Xdata = np.load('6a_effector_locations.npy')

idxs = np.arange(0, len(Xdata), 1, dtype='int')
np.random.shuffle(idxs)
device='cpu'
lossfn = nn.MSELoss()
shuffled_X = Xdata[idxs]

x_train, x_val = np.split(shuffled_X, [12000])


x_train = torch.from_numpy(x_train).float().to(device)
x_val = torch.from_numpy(x_val).float().to(device)
import os


import torch.nn as nn
class Net_ik(nn.Module):
    def __init__(self, input_dim, hidden, output_dim, load_model=None):
        super(Net_ik, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden)
        self.fc12 = nn.Linear(hidden, hidden)
        self.fc2 = nn.Linear(hidden, output_dim)
        self.sigmoid = nn.Sigmoid()
        self.lossfn = nn.MSELoss()
        self.optimiser = torch.optim.Adam(params=self.parameters(), lr=1e-3)
        if load_model!=None:
            self.load_model = torch.load(load_model, weights_only=False)

    def forward(self, x):
        out = self.fc1(x)
        out = out.relu()
        out = self.fc12(out)
        out = out.relu()
        out = self.fc2(out)
        return out
    
    def train_ik(self, x):
        self.optimiser.zero_grad()
        im_pred = self.forward(x)
        pred_loc = self.fw_kin(im_pred)
        loss = self.lossfn(pred_loc, x)
        loss.backward()
        self.optimiser.step()
        return loss.item()
    
    def return_matrix(self, thetak, ak, dk, alphak, batch_size):
        cos = lambda x: torch.cos(x)
        sin = lambda x: torch.sin(x)
        T = torch.zeros((batch_size, 4, 4))
        # define denavit hartenberg transformations
        T[:, 0, 0] = cos(thetak)
        T[:, 0, 1] = -cos(alphak)*sin(thetak)
        T[:, 0, 2] = sin(alphak)*sin(thetak)
        T[:, 0, 3] = ak*cos(thetak)
        T[:, 1, 0] = sin(thetak)
        T[:, 1, 1] = cos(alphak)*cos(thetak)
        T[:, 1, 2] = -sin(alphak)*cos(thetak)
        T[:, 1, 3] = ak*sin(thetak)
        T[:, 2, 1] = sin(alphak)
        T[:, 2, 2] = cos(alphak)
        T[:, 2, 3] = dk
        T[:, 3, 3] = 1
        return T
    
    def fw_kin(self, angles):
        batch_size = angles.shape[0]
        # define lengths
        l1 = 0.290
        l2 = 0.270
        l3 = 0.070
        l4 = 0.134
        l5 = 0.168
        l6 = 0.072
        # take each angle
        q1 = angles[:, 0]
        q2 = angles[:, 1]
        q3 = angles[:, 2]
        q4 = angles[:, 3]
        q5 = angles[:, 4]
        q6 = angles[:, 5]
        # scale to ranges
        q1 = 5.76*(q1-0.5)
        q2 = 3.84*(q1-0.5)
        q3 = 1.22+(q3*0.7)
        q4 = 5.58*(q4-0.5)
        q5 = 4.18*(q5-0.5)
        q6 = 6.28*q6
        # generate denavit hartenberg transformations
        T10 = self.return_matrix(q1, torch.zeros(batch_size), torch.ones(batch_size)*l1, -torch.pi/2 * torch.ones(batch_size), batch_size)
        T21 = self.return_matrix(q2, torch.ones(batch_size)*l2, torch.zeros(batch_size), torch.zeros(batch_size), batch_size)
        T32 = self.return_matrix(q3, torch.ones(batch_size)*l3, torch.ones(batch_size)*l4, -torch.pi/2*torch.ones(batch_size), batch_size)
        T43 = self.return_matrix(q4, torch.zeros(batch_size), torch.ones(batch_size)*l5, torch.ones(batch_size)*torch.pi/2, batch_size)
        T54 = self.return_matrix(q5, torch.ones(batch_size)*l6, torch.zeros(batch_size), torch.ones(batch_size)*-torch.pi/2, batch_size)
        T65 = self.return_matrix(q6, torch.zeros(batch_size), torch.zeros(batch_size), torch.zeros(batch_size), batch_size)
        # Work through links
        T20 = torch.bmm(T10, T21)
        T30 = torch.bmm(T20, T32)
        T40 = torch.bmm(T30, T43)
        T50 = torch.bmm(T40, T54)
        T60 = torch.bmm(T50, T65)
        locs = T60[:, :-1, -1]
        return locs
    
class Net(nn.Module):
    def __init__(self, input_dim, hidden, output_dim):
        super(Net, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden)
        self.fc2 = nn.Linear(hidden, output_dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.fc1(x)
        out = out.relu()
        out = self.fc2(out)
        return out

Netsizes = [5, 7, 9, 10, 15, 20, 50, 100, 250]
accuracies_outMLP = np.zeros((9, 10))
parameters_outMLP = np.zeros((9, 10))
accuracies_outMLP2L = np.zeros((9, 10))
parameters_outMLP2L = np.zeros((9, 10))

penalty_accuracies_outMLP = np.zeros((9, 10))
penalty_parameters_outMLP = np.zeros((9, 10))
penalty_accuracies_outMLP2L = np.zeros((9, 10))
penalty_parameters_outMLP2L = np.zeros((9, 10))

penalty7_accuracies_outMLP = np.zeros((9, 10))
penalty7_parameters_outMLP = np.zeros((9, 10))
penalty7_accuracies_outMLP2L = np.zeros((9, 10))
penalty7_parameters_outMLP2L = np.zeros((9, 10))

def trainables_MLP_1L(Netsize):
    return 9*Netsize + 9 + Netsize

def trainables_MLP_2L(Netsize):
    return 9*Netsize + Netsize**2 + 9 + 2*Netsize


for i, N in enumerate(Netsizes):
    for run in range(10):
        model_2l = torch.load(os.getcwd()+'//Inverse_Kinematics/Inverse Kinematics Model MLP 2L, N='+str(N)+' run '+str(run)+'.pt', weights_only=False)
        pred_2l = model_2l.forward(x_val)
        locs = model_2l.fw_kin(pred_2l)
        loss = lossfn(locs, x_val)
        accuracies_outMLP2L[i, run] = loss.item()
        parameters_outMLP2L[i, run] = trainables_MLP_2L(N)
        
        
        
        #%%
class Net_ik(nn.Module):
    def __init__(self, input_dim, hidden, output_dim, lr=1e-3):
        super(Net_ik, self).__init__()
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
    
    def train_ik(self, x, penalty=True, penalty_lambda=1e-5):
        self.optimiser.zero_grad()
        activations = self.forward(x, returnacts=True)
        im_pred = activations[-1]
        pred_loc = self.fw_kin(im_pred)
        loss = self.lossfn(pred_loc, x)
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
        loss.backward()
        self.optimiser.step()
        return loss.item()
    
    def return_matrix(self, thetak, ak, dk, alphak, batch_size):
        cos = lambda x: torch.cos(x)
        sin = lambda x: torch.sin(x)
        T = torch.zeros((batch_size, 4, 4))
        # define denavit hartenberg transformations
        T[:, 0, 0] = cos(thetak)
        T[:, 0, 1] = -cos(alphak)*sin(thetak)
        T[:, 0, 2] = sin(alphak)*sin(thetak)
        T[:, 0, 3] = ak*cos(thetak)
        T[:, 1, 0] = sin(thetak)
        T[:, 1, 1] = cos(alphak)*cos(thetak)
        T[:, 1, 2] = -sin(alphak)*cos(thetak)
        T[:, 1, 3] = ak*sin(thetak)
        T[:, 2, 1] = sin(alphak)
        T[:, 2, 2] = cos(alphak)
        T[:, 2, 3] = dk
        T[:, 3, 3] = 1
        return T
    
    def fw_kin(self, angles):
        batch_size = angles.shape[0]
        # define lengths
        l1 = 0.290
        l2 = 0.270
        l3 = 0.070
        l4 = 0.134
        l5 = 0.168
        l6 = 0.072
        # take each angle
        q1 = angles[:, 0]
        q2 = angles[:, 1]
        q3 = angles[:, 2]
        q4 = angles[:, 3]
        q5 = angles[:, 4]
        q6 = angles[:, 5]
        # scale to ranges
        q1 = 5.76*(q1-0.5)
        q2 = 3.84*(q1-0.5)
        q3 = 1.22+(q3*0.7)
        q4 = 5.58*(q4-0.5)
        q5 = 4.18*(q5-0.5)
        q6 = 6.28*q6
        # generate denavit hartenberg transformations
        T10 = self.return_matrix(q1, torch.zeros(batch_size), torch.ones(batch_size)*l1, -torch.pi/2 * torch.ones(batch_size), batch_size)
        T21 = self.return_matrix(q2, torch.ones(batch_size)*l2, torch.zeros(batch_size), torch.zeros(batch_size), batch_size)
        T32 = self.return_matrix(q3, torch.ones(batch_size)*l3, torch.ones(batch_size)*l4, -torch.pi/2*torch.ones(batch_size), batch_size)
        T43 = self.return_matrix(q4, torch.zeros(batch_size), torch.ones(batch_size)*l5, torch.ones(batch_size)*torch.pi/2, batch_size)
        T54 = self.return_matrix(q5, torch.ones(batch_size)*l6, torch.zeros(batch_size), torch.ones(batch_size)*-torch.pi/2, batch_size)
        T65 = self.return_matrix(q6, torch.zeros(batch_size), torch.zeros(batch_size), torch.zeros(batch_size), batch_size)
        # Work through links
        T20 = torch.bmm(T10, T21)
        T30 = torch.bmm(T20, T32)
        T40 = torch.bmm(T30, T43)
        T50 = torch.bmm(T40, T54)
        T60 = torch.bmm(T50, T65)
        locs = T60[:, :-1, -1]
        return locs
    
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
        
for i, N in enumerate(Netsizes):
    for run in range(10):        
        model_2l = torch.load(os.getcwd()+'//MLP_Penalties/Inverse Kinematics Model MLP 2L, N='+str(N)+' run '+str(run)+'_penalties.pt', weights_only=False)
        pred_2l = model_2l.forward(x_val)
        locs = model_2l.fw_kin(pred_2l)
        loss = lossfn(locs, x_val)
        penalty_accuracies_outMLP2L[i, run] = loss.item()
        penalty_parameters_outMLP2L[i, run] = trainables_MLP_2L(N)
        
for i, N in enumerate(Netsizes):
    for run in range(10):        
        model_2l = torch.load(os.getcwd()+'//MLP_Penalties/Inverse Kinematics Model MLP 2L, N='+str(N)+' run '+str(run)+'_penalties min7.pt', weights_only=False)
        pred_2l = model_2l.forward(x_val)
        locs = model_2l.fw_kin(pred_2l)
        loss = lossfn(locs, x_val)
        penalty7_accuracies_outMLP2L[i, run] = loss.item()
        penalty7_parameters_outMLP2L[i, run] = trainables_MLP_2L(N)
        
#%%
        
class Net_ik(nn.Module):
    def __init__(self, input_dim, hidden, output_dim, load_model=None):
        super(Net_ik, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden)
        self.fc2 = nn.Linear(hidden, output_dim)
        self.sigmoid = nn.Sigmoid()
        self.lossfn = nn.MSELoss()
        self.optimiser = torch.optim.Adam(params=self.parameters(), lr=1e-3)
        if load_model!=None:
            self.load_model = torch.load(load_model, weights_only=False)

    def forward(self, x):
        out = self.fc1(x)
        out = out.relu()
        out = self.fc2(out)
        return out
    
    def train_ik(self, x):
        self.optimiser.zero_grad()
        im_pred = self.forward(x)
        pred_loc = self.fw_kin(im_pred)
        loss = self.lossfn(pred_loc, x)
        loss.backward()
        self.optimiser.step()
        return loss.item()
    
    def return_matrix(self, thetak, ak, dk, alphak, batch_size):
        cos = lambda x: torch.cos(x)
        sin = lambda x: torch.sin(x)
        T = torch.zeros((batch_size, 4, 4))
        # define denavit hartenberg transformations
        T[:, 0, 0] = cos(thetak)
        T[:, 0, 1] = -cos(alphak)*sin(thetak)
        T[:, 0, 2] = sin(alphak)*sin(thetak)
        T[:, 0, 3] = ak*cos(thetak)
        T[:, 1, 0] = sin(thetak)
        T[:, 1, 1] = cos(alphak)*cos(thetak)
        T[:, 1, 2] = -sin(alphak)*cos(thetak)
        T[:, 1, 3] = ak*sin(thetak)
        T[:, 2, 1] = sin(alphak)
        T[:, 2, 2] = cos(alphak)
        T[:, 2, 3] = dk
        T[:, 3, 3] = 1
        return T
    
    def fw_kin(self, angles):
        batch_size = angles.shape[0]
        # define lengths
        l1 = 0.290
        l2 = 0.270
        l3 = 0.070
        l4 = 0.134
        l5 = 0.168
        l6 = 0.072
        # take each angle
        q1 = angles[:, 0]
        q2 = angles[:, 1]
        q3 = angles[:, 2]
        q4 = angles[:, 3]
        q5 = angles[:, 4]
        q6 = angles[:, 5]
        # scale to ranges
        q1 = 5.76*(q1-0.5)
        q2 = 3.84*(q1-0.5)
        q3 = 1.22+(q3*0.7)
        q4 = 5.58*(q4-0.5)
        q5 = 4.18*(q5-0.5)
        q6 = 6.28*q6
        # generate denavit hartenberg transformations
        T10 = self.return_matrix(q1, torch.zeros(batch_size), torch.ones(batch_size)*l1, -torch.pi/2 * torch.ones(batch_size), batch_size)
        T21 = self.return_matrix(q2, torch.ones(batch_size)*l2, torch.zeros(batch_size), torch.zeros(batch_size), batch_size)
        T32 = self.return_matrix(q3, torch.ones(batch_size)*l3, torch.ones(batch_size)*l4, -torch.pi/2*torch.ones(batch_size), batch_size)
        T43 = self.return_matrix(q4, torch.zeros(batch_size), torch.ones(batch_size)*l5, torch.ones(batch_size)*torch.pi/2, batch_size)
        T54 = self.return_matrix(q5, torch.ones(batch_size)*l6, torch.zeros(batch_size), torch.ones(batch_size)*-torch.pi/2, batch_size)
        T65 = self.return_matrix(q6, torch.zeros(batch_size), torch.zeros(batch_size), torch.zeros(batch_size), batch_size)
        # Work through links
        T20 = torch.bmm(T10, T21)
        T30 = torch.bmm(T20, T32)
        T40 = torch.bmm(T30, T43)
        T50 = torch.bmm(T40, T54)
        T60 = torch.bmm(T50, T65)
        locs = T60[:, :-1, -1]
        return locs
    
class Net(nn.Module):
    def __init__(self, input_dim, hidden, output_dim):
        super(Net, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden)
        self.fc2 = nn.Linear(hidden, output_dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.fc1(x)
        out = out.relu()
        out = self.fc2(out)
        return out
    
for i, N in enumerate(Netsizes):
    for run in range(10):
        model_1l = torch.load(os.getcwd()+'//Inverse_Kinematics/Inverse Kinematics Model MLP 1L, N='+str(N)+' run '+str(run)+'.pt', weights_only=False)
        pred_1l = model_1l.forward(x_val)
        locs = model_2l.fw_kin(pred_1l)
        loss = lossfn(locs, x_val)
        accuracies_outMLP[i, run] = loss.item()
        parameters_outMLP[i, run] = trainables_MLP_1L(N)
#%%
class Net_ik(nn.Module):
    def __init__(self, input_dim, hidden, output_dim, lr=1e-3):
        super(Net_ik, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden)
        self.fc2 = nn.Linear(hidden, output_dim)
        self.sigmoid = nn.Sigmoid()
        self.optimiser = optim.Adam(self.parameters(), lr=lr)
        self.lossfn = nn.MSELoss()

    def forward(self, x, returnacts=False):
        h1 = self.fc1(x)
        a1 = h1.relu()
        out = self.fc2(a1)
        if returnacts == False:
            return out
        else:
            return [a1, out]
    
    def train_ik(self, x, penalty=True, penalty_lambda=1e-5):
        self.optimiser.zero_grad()
        activations = self.forward(x, returnacts=True)
        im_pred = activations[-1]
        pred_loc = self.fw_kin(im_pred)
        loss = self.lossfn(pred_loc, x)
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
        loss.backward()
        self.optimiser.step()
        return loss.item()
    
    def return_matrix(self, thetak, ak, dk, alphak, batch_size):
        cos = lambda x: torch.cos(x)
        sin = lambda x: torch.sin(x)
        T = torch.zeros((batch_size, 4, 4))
        # define denavit hartenberg transformations
        T[:, 0, 0] = cos(thetak)
        T[:, 0, 1] = -cos(alphak)*sin(thetak)
        T[:, 0, 2] = sin(alphak)*sin(thetak)
        T[:, 0, 3] = ak*cos(thetak)
        T[:, 1, 0] = sin(thetak)
        T[:, 1, 1] = cos(alphak)*cos(thetak)
        T[:, 1, 2] = -sin(alphak)*cos(thetak)
        T[:, 1, 3] = ak*sin(thetak)
        T[:, 2, 1] = sin(alphak)
        T[:, 2, 2] = cos(alphak)
        T[:, 2, 3] = dk
        T[:, 3, 3] = 1
        return T
    
    def fw_kin(self, angles):
        batch_size = angles.shape[0]
        # define lengths
        l1 = 0.290
        l2 = 0.270
        l3 = 0.070
        l4 = 0.134
        l5 = 0.168
        l6 = 0.072
        # take each angle
        q1 = angles[:, 0]
        q2 = angles[:, 1]
        q3 = angles[:, 2]
        q4 = angles[:, 3]
        q5 = angles[:, 4]
        q6 = angles[:, 5]
        # scale to ranges
        q1 = 5.76*(q1-0.5)
        q2 = 3.84*(q1-0.5)
        q3 = 1.22+(q3*0.7)
        q4 = 5.58*(q4-0.5)
        q5 = 4.18*(q5-0.5)
        q6 = 6.28*q6
        # generate denavit hartenberg transformations
        T10 = self.return_matrix(q1, torch.zeros(batch_size), torch.ones(batch_size)*l1, -torch.pi/2 * torch.ones(batch_size), batch_size)
        T21 = self.return_matrix(q2, torch.ones(batch_size)*l2, torch.zeros(batch_size), torch.zeros(batch_size), batch_size)
        T32 = self.return_matrix(q3, torch.ones(batch_size)*l3, torch.ones(batch_size)*l4, -torch.pi/2*torch.ones(batch_size), batch_size)
        T43 = self.return_matrix(q4, torch.zeros(batch_size), torch.ones(batch_size)*l5, torch.ones(batch_size)*torch.pi/2, batch_size)
        T54 = self.return_matrix(q5, torch.ones(batch_size)*l6, torch.zeros(batch_size), torch.ones(batch_size)*-torch.pi/2, batch_size)
        T65 = self.return_matrix(q6, torch.zeros(batch_size), torch.zeros(batch_size), torch.zeros(batch_size), batch_size)
        # Work through links
        T20 = torch.bmm(T10, T21)
        T30 = torch.bmm(T20, T32)
        T40 = torch.bmm(T30, T43)
        T50 = torch.bmm(T40, T54)
        T60 = torch.bmm(T50, T65)
        locs = T60[:, :-1, -1]
        return locs
    
class Net(nn.Module):
    def __init__(self, input_dim, hidden, output_dim, lr=1e-3):
        super(Net, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden)
        self.fc2 = nn.Linear(hidden, output_dim)
        self.sigmoid = nn.Sigmoid()
        self.optimiser = optim.Adam(self.parameters(), lr=lr)
        self.lossfn = nn.MSELoss()

    def forward(self, x, returnacts=False):
        h1 = self.fc1(x)
        a1 = h1.relu()
        out = self.fc2(a1)
        if returnacts == False:
            return out
        else:
            return [a1, out]

for i, N in enumerate(Netsizes):
    for run in range(10):
        model_1l = torch.load(os.getcwd()+'//MLP_Penalties/Inverse Kinematics Model MLP 1L, N='+str(N)+' run '+str(run)+'_penalties.pt', weights_only=False)
        pred_1l = model_1l.forward(x_val)
        locs = model_2l.fw_kin(pred_1l)
        loss = lossfn(locs, x_val)
        penalty_accuracies_outMLP[i, run] = loss.item()
        penalty_parameters_outMLP[i, run] = trainables_MLP_1L(N)
        
for i, N in enumerate(Netsizes):
    for run in range(10):
        model_1l = torch.load(os.getcwd()+'//MLP_Penalties/Inverse Kinematics Model MLP 1L, N='+str(N)+' run '+str(run)+'_penalties min7.pt', weights_only=False)
        pred_1l = model_1l.forward(x_val)
        locs = model_2l.fw_kin(pred_1l)
        loss = lossfn(locs, x_val)
        penalty7_accuracies_outMLP[i, run] = loss.item()
        penalty7_parameters_outMLP[i, run] = trainables_MLP_1L(N)
        #%%
import scipy.stats as stats

plt.figure(dpi=1200, figsize=(6,4))
plt.title('Inverse Kinematics 1L', fontsize=14)
plt.ylim(0, 0.01)
plt.semilogx(parameters_outMLP.mean(axis=1), np.mean(accuracies_outMLP, axis=1), color='black', label='1 Hidden Layer (MLP No Penalty)', marker='o')
plt.fill_between(parameters_outMLP.mean(axis=1), np.mean(accuracies_outMLP, axis=1)+np.std(accuracies_outMLP, axis=1), np.mean(accuracies_outMLP, axis=1)-np.std(accuracies_outMLP, axis=1), lw=0, alpha=0.2, color='black')
plt.semilogx(parameters_outMLP.mean(axis=1), np.mean(penalty_accuracies_outMLP, axis=1), color='red', label='2 Hidden Layer (Penalty $\lambda=10^{-5}$)', marker='x')
plt.fill_between(parameters_outMLP.mean(axis=1), np.mean(penalty_accuracies_outMLP, axis=1)+np.std(penalty_accuracies_outMLP, axis=1), np.mean(penalty_accuracies_outMLP, axis=1)-np.std(penalty_accuracies_outMLP, axis=1), lw=0, alpha=0.2, color='red')
plt.semilogx(parameters_outMLP.mean(axis=1), np.mean(penalty7_accuracies_outMLP, axis=1), color='xkcd:brick', label='2 Hidden Layer (Penalty $\lambda=10^{-7}$)', marker='x')
plt.fill_between(parameters_outMLP.mean(axis=1), np.mean(penalty7_accuracies_outMLP, axis=1)+np.std(penalty7_accuracies_outMLP, axis=1), np.mean(penalty7_accuracies_outMLP, axis=1)-np.std(penalty7_accuracies_outMLP, axis=1), lw=0, alpha=0.2, color='xkcd:brick')
plt.xlabel('Trainable Parameters', fontsize=14)
plt.ylabel('Mean Squared Error', fontsize=14)
plt.legend(frameon=False, ncols=1)
plt.show()
#%%


plt.figure(dpi=1200, figsize=(6,4))
plt.ylim(0, 0.01)
plt.title('Inverse Kinematics 2L', fontsize=14)
plt.semilogx(parameters_outMLP2L.mean(axis=1), np.mean(accuracies_outMLP2L, axis=1), color='black', label='2 Hidden Layer (MLP No Penalty)', marker='o')
plt.fill_between(parameters_outMLP2L.mean(axis=1), np.mean(accuracies_outMLP2L, axis=1)+np.std(accuracies_outMLP2L, axis=1), np.mean(accuracies_outMLP2L, axis=1)-np.std(accuracies_outMLP2L, axis=1), lw=0, alpha=0.2, color='black')
plt.semilogx(parameters_outMLP2L.mean(axis=1), np.mean(penalty_accuracies_outMLP2L, axis=1), color='red', label='2 Hidden Layer (Penalty $\lambda=10^{-5}$)', marker='x')
plt.fill_between(parameters_outMLP2L.mean(axis=1), np.mean(penalty_accuracies_outMLP2L, axis=1)+np.std(penalty_accuracies_outMLP2L, axis=1), np.mean(penalty_accuracies_outMLP2L, axis=1)-np.std(penalty_accuracies_outMLP2L, axis=1), lw=0, alpha=0.2, color='red')
plt.semilogx(parameters_outMLP2L.mean(axis=1), np.mean(penalty7_accuracies_outMLP2L, axis=1), color='xkcd:brick', label='2 Hidden Layer (Penalty $\lambda=10^{-7}$)', marker='x')
plt.fill_between(parameters_outMLP2L.mean(axis=1), np.mean(penalty7_accuracies_outMLP2L, axis=1)+np.std(penalty7_accuracies_outMLP2L, axis=1), np.mean(penalty7_accuracies_outMLP2L, axis=1)-np.std(penalty7_accuracies_outMLP2L, axis=1), lw=0, alpha=0.2, color='xkcd:brick')
plt.xlabel('Trainable Parameters', fontsize=14)
plt.ylabel('Mean Squared Error', fontsize=14)
plt.legend(frameon=False, ncols=1)
plt.show()
