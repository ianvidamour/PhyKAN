"""Branch from a single continuous training history for each width and noise level."""
from hashlib import sha256
import time

import numpy as np
import pandas as pd
import torch

from train import Robot, dataset, rate, HERE, SWITCH, STEPS
from confirm import LEVELS

ROOT = HERE/'switch'
RUNS = [6,7,8,9]
WIDTHS = (12,15)
FACTORS = (1.,.3,.1,.03)


def train(width, noise):
    folder = ROOT/f'{width}_{noise}'
    folder.mkdir(parents=True,exist_ok=True)
    start = time.monotonic()
    net = Robot(width,2,[81000+r for r in RUNS])
    x,y,vx,vy = dataset(noise,RUNS)
    rng = torch.Generator(device='cuda').manual_seed(1701)
    draws = torch.randint(12000,(STEPS,500),generator=rng,device='cuda')
    digest = sha256(draws[SWITCH:].cpu().numpy().tobytes()).hexdigest()
    branch = folder/'branch.pt'

    def phase(factor):
        continuous = factor is None
        path = branch if continuous else folder/f'{factor}.pt'
        csv = path.with_suffix('.csv')
        if path.exists() and csv.exists():
            return
        first,end = (0,SWITCH) if continuous else (SWITCH,STEPS)
        multiplier = 1. if continuous else factor
        lr = torch.tensor(.01,device='cuda')
        opt = torch.optim.Adam(net.params,lr=lr,fused=True,capturable=True)
        index = torch.tensor([first],device='cuda')
        if not continuous:
            state = torch.load(branch,weights_only=True)
            assert state['digest']==digest and state['runs']==RUNS
            assert (state['width'],state['noise'],state['steps'])==(width,noise,SWITCH)
            with torch.no_grad():
                for p,w in zip(net.params,state['filters'],strict=True):
                    p.copy_(w)
                    assert torch.equal(p,w.to(p.device))
            opt.load_state_dict(state['adam'])
            lr = opt.param_groups[0]['lr']
            for i,p in enumerate(net.params):
                assert opt.state[p]['step'].item()==first
                for key in ('exp_avg','exp_avg_sq'):
                    assert torch.equal(opt.state[p][key],state['adam']['state'][i][key])

        def step():
            opt.zero_grad(set_to_none=True)
            ids = draws.index_select(0,index)[0]
            index.add_(1)
            net.backward(x.index_select(1,ids),y.index_select(1,ids),not continuous)
            opt.step()

        rows = []
        @torch.no_grad()
        def measure(stop):
            assert index.item()==stop and all(opt.state[p]['step'].item()==stop for p in net.params)
            def mse(mode):
                return (net.forward(vx,mode)[-1]-vy).square().mean((1,2)).cpu().numpy()
            a,b = mse(False),mse(True)
            assert np.isfinite(a).all() and np.isfinite(b).all()
            rows.append(pd.DataFrame(dict(width=width,noise=noise,run=RUNS,steps=stop,
                                          lr=lr.item(),validation=a,discrete_validation=b)))
            if stop%20000==0:
                print(width,noise,factor,stop,round(time.monotonic()-start,1),flush=True)

        if first:
            measure(first)
        for n in range(first+1,first+4):
            lr.fill_(rate('original',n)*multiplier)
            step()
            measure(n)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step()
        previous = first+3
        stops = set(range(first+1001,end,1000)) | set(range(first+20000,end+1,20000))
        if first:
            stops.update(first+n for n in (10,30,100,300,1000))
        for stop in sorted(stops):
            assert rate('original',previous+1)==rate('original',stop)
            lr.fill_(rate('original',stop)*multiplier)
            for _ in range(stop-previous):
                graph.replay()
            measure(stop)
            previous = stop
        assert previous==end
        result = dict(width=width,depth=2,noise=noise,runs=RUNS,steps=end,digest=digest,
                      factor=factor,filters=[p.detach().cpu() for p in net.params])
        if continuous:
            result['adam'] = opt.state_dict()
        torch.save(result,path)
        pd.concat(rows).to_csv(csv,index=False)

    phase(None)
    for factor in FACTORS:
        phase(factor)


if __name__=='__main__':
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        for width in WIDTHS:
            for noise in LEVELS:
                train(width,noise)
