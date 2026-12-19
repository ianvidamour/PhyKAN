"""Independently replay the switch in the original CPU trainer for one run per width."""
from hashlib import sha256

import numpy as np
import pandas as pd
import torch

from switch_train import SWITCH, STEPS, ROOT, RUNS, FACTORS, WIDTHS
from evaluate import load, restore


def replay(width, draws):
    noise = .01
    run = RUNS[0]
    folder = ROOT/f'{width}_{noise}'
    path = folder/'branch.pt'
    state = torch.load(path,map_location='cpu',weights_only=True)
    assert state['digest']==sha256(draws.numpy().tobytes()).hexdigest()
    ids = np.random.RandomState(run).permutation(15000)
    x = load('PreNoise_6a_joint_angles',noise)[ids]
    y = load('Noised_6a_effector_locations',noise)[ids]
    rows = []
    for factor in FACTORS:
        net = restore(path,run)
        log = pd.read_csv(folder/f'{factor}.csv')
        ref = log[log.run==run].set_index('steps')
        for i,p in enumerate(net.filter_params):
            saved = state['adam']['state'][i]
            net.filter_optim.state[p] = dict(step=saved['step'].clone(),
                exp_avg=saved['exp_avg'][0].clone(),exp_avg_sq=saved['exp_avg_sq'][0].clone())
        for n in range(1,11):
            lr = .01*.99**(80 if n==1 else 81)*factor
            net.filter_optim.param_groups[0]['lr'] = lr
            batch = draws[n-1]
            net.train(x[batch],y[batch],lamda=1e-5,discrete=True,input_sigmoid=False)
            if n in (1,2,3,10):
                with torch.no_grad():
                    out = net.forward(x[12000:],input_sigmoid=False)[-1]
                    mse = net.lossfn(out,y[12000:]).item()
                rows.append(dict(width=width,factor=factor,steps=SWITCH+n,
                                 cpu=mse,gpu=ref.loc[SWITCH+n,'validation']))
    data = pd.DataFrame(rows)
    data.to_csv(folder/'replay.csv',index=False)
    print((data.cpu/data.gpu-1).abs().groupby(data.steps).max())


if __name__=='__main__':
    torch.set_num_threads(3)
    rng = torch.Generator(device='cuda').manual_seed(1701)
    draws = torch.randint(12000,(STEPS,500),generator=rng,device='cuda')[SWITCH:].cpu()
    for width in WIDTHS:
        if (ROOT/f'{width}_0.01/0.03.csv').exists():
            replay(width,draws)
