"""Load a selected robot on CPU from the filter tensors and source lookup tables."""
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
ROBOT = ROOT.parents[3]/'Six_axis_Robot_Noised'
sys.path.insert(0,str(ROBOT))
from PhyKAN_Util import PhyKAN


def load_model(noise):
    state = torch.load(ROOT/f'model_{noise}.pt',map_location='cpu',weights_only=True)
    assert noise==state['noise']
    low,high = [np.load(ROBOT/f'{name}FilterVals.npy') for name in ('Low','High')]
    model = PhyKAN(state['shape'],state['filters_per_edge'],low,high,lr=state['initial'])
    model.sched1 = torch.optim.lr_scheduler.ExponentialLR(model.filter_optim,gamma=state['decay'])
    with torch.no_grad():
        for p,w in zip(model.filter_params,state['filters'],strict=True):
            p.copy_(w)
    assert sum(p.numel() for p in model.filter_params)==state['parameters']<=2000
    return model


@torch.no_grad()
def predict(x,noise=.05,discrete=False):
    """Return XYZ for one or more original six-column pre-noise inputs."""
    x = torch.as_tensor(x,dtype=torch.float32,device='cpu')
    if x.ndim==1:
        x = x[None,:]
    if x.ndim!=2 or x.shape[1]!=6:
        raise ValueError('Expected six input columns.')
    return load_model(noise).forward(x,input_sigmoid=False,discrete=discrete)[-1]
