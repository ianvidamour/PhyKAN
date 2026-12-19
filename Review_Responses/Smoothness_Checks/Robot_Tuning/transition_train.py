"""Compare linear filter interpolation with two abrupt switch times."""
from hashlib import sha256
import time

import numpy as np
import pandas as pd
import torch

from robot_model import Robot, Bank, nearest, dataset, HERE
from switch_train import ROOT as SOURCE, WIDTHS, LEVELS, RUNS, SWITCH, STEPS, rate

ROOT = HERE/'transition'
FACTOR = .3
RAMP = 10000
ARMS = ('ramp','delayed')


def schedule(arm):
    j = np.arange(1,STEPS-SWITCH+1)
    if arm=='ramp':
        return np.minimum((j-.5)/RAMP,1.)
    if arm=='delayed':
        return (j>RAMP//2).astype(float)
    if arm=='abrupt':
        return np.ones(len(j))
    raise ValueError(arm)


class Transition(Robot):
    def forward(self,x,discrete):
        # Boolean modes always evaluate the unchanged source readouts.
        if isinstance(discrete,bool):
            return super().forward(x,discrete)
        alpha = discrete
        outputs = []
        u = x.transpose(1,2)
        for i,p in enumerate(self.params):
            freq = (4e6/np.pi)*torch.atan((np.pi*10**(3.65+1.5*u))/4e6)
            gain, low, high = self.ref.sig(p).unbind(-1)
            gain = 3*(gain-.5)
            gain = torch.where(gain==0,.01,gain)
            low, high = 10**(3.65+1.9*low), 10**(3.65+1.9*high)
            raw = torch.stack((gain,low,high),-1)
            # Keep the original straight-through derivative at every blend.
            with torch.no_grad():
                rounded = torch.stack((gain+gain.round(decimals=2)-gain,
                                       nearest(low,self.low),nearest(high,self.high)),-1)
                mixed = torch.lerp(raw,rounded,alpha)
            filters = (raw-raw.detach())+mixed
            z = Bank.apply(freq,filters)
            outputs.append(z.transpose(1,2))
            if i+1<len(self.params):
                u = self.ref.sig(z)
        return outputs


def train(width,noise,arm):
    folder = ROOT/f'{width}_{noise}'
    folder.mkdir(parents=True,exist_ok=True)
    source = SOURCE/f'{width}_{noise}'/'branch.pt'
    identity = sha256(source.read_bytes()).hexdigest()
    path = folder/f'{arm}.pt'
    csv = path.with_suffix('.csv')
    weights = schedule(arm)
    assert weights.sum()==(20000 if arm=='abrupt' else 15000)
    if path.exists() and csv.exists():
        saved = torch.load(path,map_location='cpu',weights_only=True)
        assert saved['branch']==identity and saved['factor']==FACTOR and saved['ramp']==RAMP
        return
    start = time.monotonic()
    state = torch.load(source,weights_only=True)
    assert (state['width'],state['noise'],state['runs'],state['steps'])==(width,noise,RUNS,SWITCH)
    net = Transition(width,2,[81000+r for r in RUNS])
    x,y,vx,vy = dataset(noise,RUNS)
    rng = torch.Generator(device='cuda').manual_seed(1701)
    draws = torch.randint(12000,(STEPS,500),generator=rng,device='cuda')
    assert sha256(draws[SWITCH:].cpu().numpy().tobytes()).hexdigest()==state['digest']
    with torch.no_grad():
        for p,q in zip(net.params,state['filters'],strict=True):
            p.copy_(q)
            assert torch.equal(p.cpu(),q)
    opt = torch.optim.Adam(net.params,lr=torch.tensor(.01,device='cuda'),fused=True,capturable=True)
    opt.load_state_dict(state['adam'])
    for i,p in enumerate(net.params):
        for key in ('step','exp_avg','exp_avg_sq'):
            assert torch.equal(opt.state[p][key],state['adam']['state'][i][key])
    lr = opt.param_groups[0]['lr']
    blend = torch.tensor(weights,dtype=torch.float32,device='cuda')
    index = torch.tensor([SWITCH],device='cuda')

    def step():
        opt.zero_grad(set_to_none=True)
        ids = draws.index_select(0,index)[0]
        alpha = blend.index_select(0,index-SWITCH)[0]
        index.add_(1)
        net.backward(x.index_select(1,ids),y.index_select(1,ids),alpha)
        opt.step()
        return alpha

    rows = []
    @torch.no_grad()
    def measure(stop,alpha):
        assert index.item()==stop and all(opt.state[p]['step'].item()==stop for p in net.params)
        if stop>SWITCH:
            assert alpha.item()==np.float32(weights[stop-SWITCH-1])
        def mse(mode):
            return (net.forward(vx,mode)[-1]-vy).square().mean((1,2)).cpu().numpy()
        a,b = mse(False),mse(True)
        assert np.isfinite(a).all() and np.isfinite(b).all()
        rows.append(pd.DataFrame(dict(width=width,noise=noise,run=RUNS,arm=arm,steps=stop,
            alpha=alpha.item(),lr=lr.item(),validation=a,discrete_validation=b)))

    measure(SWITCH,torch.tensor(0.))
    for n in range(SWITCH+1,SWITCH+4):
        lr.fill_(rate('original',n)*FACTOR)
        measure(n,step())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        alpha = step()
    previous = SWITCH+3
    stops = set(range(SWITCH+1001,STEPS,1000)) | {STEPS,85000,90000}
    stops.update(SWITCH+n for n in (10,30,100,300,1000))
    for stop in sorted(stops):
        assert rate('original',previous+1)==rate('original',stop)
        lr.fill_(rate('original',stop)*FACTOR)
        for _ in range(stop-previous):
            graph.replay()
        measure(stop,alpha)
        previous = stop
    torch.save(dict(width=width,depth=2,noise=noise,arm=arm,runs=RUNS,steps=previous,
                    branch=identity,digest=state['digest'],factor=FACTOR,ramp=RAMP,
                    filters=[p.detach().cpu() for p in net.params]),path)
    pd.concat(rows).to_csv(csv,index=False)
    print(width,noise,arm,previous,round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        for width in WIDTHS:
            for noise in LEVELS:
                for arm in ARMS:
                    train(width,noise,arm)
