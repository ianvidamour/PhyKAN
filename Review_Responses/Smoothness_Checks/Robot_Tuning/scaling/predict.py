"""Restore one CPU model for a particular budget, family and robot dataset."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
ROBOT = ROOT.parents[3]/'Six_axis_Robot_Noised'


def build(family,shape,filters,initial,decay):
    if family=='mlp':
        layers = []
        for i,(a,b) in enumerate(zip(shape,shape[1:])):
            if i:
                layers.append(nn.ReLU())
            layers.append(nn.Linear(a,b))
        return nn.Sequential(*layers)
    assert family=='phykan'
    if str(ROBOT) not in sys.path:
        sys.path.insert(0,str(ROBOT))
    from PhyKAN_Util import PhyKAN
    low,high = [np.load(ROBOT/f'{n}FilterVals.npy') for n in ('Low','High')]
    model = PhyKAN(shape,filters,low,high,lr=initial)
    model.sched1 = torch.optim.lr_scheduler.ExponentialLR(model.filter_optim,gamma=decay)
    return model


def parameters(model,family):
    return list(model.parameters()) if family=='mlp' else model.filter_params


@torch.no_grad()
def restore(state):
    family = state['family']
    model = build(family,state['shape'],state['filters'],state['initial'],state['decay'])
    params = parameters(model,family)
    assert sum(p.numel() for p in params)==state['count']
    for p,w in zip(params,state['weights'],strict=True):
        p.copy_(w)
    return model.eval() if family=='mlp' else model


@torch.no_grad()
def predict(x,budget=5000,family='phykan',noise=.05):
    state = torch.load(ROOT/f'{budget}_{family}'/f'model_{float(noise)}.pt',
                       map_location='cpu',weights_only=True)
    assert (state['family'],state['noise'],state['count'])==(family,noise,budget//3*3)
    x = torch.as_tensor(x,dtype=torch.float32,device='cpu')
    if x.ndim==1:
        x = x[None]
    if x.ndim!=2 or x.shape[1]!=6:
        raise ValueError('Expected six input columns.')
    model = restore(state)
    return model(x) if family=='mlp' else model.forward(x,input_sigmoid=False)[-1]
