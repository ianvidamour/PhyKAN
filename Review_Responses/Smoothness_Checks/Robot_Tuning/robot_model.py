"""Batched version of the repository's six-axis PhyKAN. Keep original data units."""
from pathlib import Path
import sys

import numpy as np
import torch

from filter_bank import Bank

HERE = Path(__file__).resolve().parent
ROBOT = HERE.parents[2]/'Six_axis_Robot_Noised'
sys.path.insert(0,str(ROBOT))
from PhyKAN_Util import PhyKAN

LOW, HIGH = [np.load(ROBOT/f'{name}FilterVals.npy') for name in ('Low','High')]
assert all((np.diff(values)>0).all() for values in (LOW,HIGH))


def original(width, depth, seed):
    torch.manual_seed(seed)
    return PhyKAN([6]+[width]*depth+[3],6,LOW,HIGH,lr=.01)


def nearest(values, grid):
    # Both hardware tables are strictly sorted. Match argmin's lower-index tie.
    v = values.detach().double().contiguous()
    index = torch.searchsorted(grid,v).clamp(1,len(grid)-1)
    left, right = grid[index-1], grid[index]
    target = torch.where(v-left<=right-v,left,right)
    return (values+target-values.detach()).float()


def dataset(noise, runs):
    def load(name):
        path = ROBOT/'Input_Data'/f'{name}_noise_k={noise}.npy'
        return torch.from_numpy(np.load(path)[:15000]).float()
    x = load('PreNoise_6a_joint_angles')
    y = load('Noised_6a_effector_locations')
    ids = np.stack([np.random.RandomState(r).permutation(15000) for r in runs])
    return tuple(t[:, :12000].cuda() for t in (x[ids],y[ids])) + tuple(
        t[:,12000:].cuda() for t in (x[ids],y[ids]))


class Robot:
    def __init__(self, width, depth, seeds):
        models = [original(width,depth,seed) for seed in seeds]
        self.ref = models[0]
        self.params = [torch.stack(layer).detach().cuda().requires_grad_()
                       for layer in zip(*(m.filter_params for m in models))]
        self.low, self.high = (torch.from_numpy(a).cuda() for a in (LOW,HIGH))

    def forward(self, x, discrete):
        outputs = []
        u = x.transpose(1,2)
        for i,p in enumerate(self.params):
            freq = (4e6/np.pi)*torch.atan((np.pi*10**(3.65+1.5*u))/4e6)
            gain, low, high = self.ref.sig(p).unbind(-1)
            gain = 3*(gain-.5)
            gain = torch.where(gain==0,.01,gain)
            low, high = 10**(3.65+1.9*low), 10**(3.65+1.9*high)
            if discrete:
                gain = gain+gain.round(decimals=2).detach()-gain.detach()
                low, high = nearest(low,self.low), nearest(high,self.high)
            z = Bank.apply(freq,torch.stack((gain,low,high),-1))
            outputs.append(z.transpose(1,2))
            if i+1<len(self.params):
                u = self.ref.sig(z)
        return outputs

    def loss(self, x, y, discrete):
        outputs = self.forward(x,discrete)
        mse = (outputs[-1]-y).square().mean((1,2))
        penalty = torch.vmap(self.ref.penalty)(outputs)
        return mse+1e-5*penalty

    def backward(self,x,y,discrete):
        loss = self.loss(x,y,discrete).sum()
        grads = torch.autograd.grad(loss,self.params,create_graph=True)
        stability = sum(g.abs().sum()*1e-5 for g in grads)
        (loss+stability).backward()
        return loss.detach(),stability.detach()
