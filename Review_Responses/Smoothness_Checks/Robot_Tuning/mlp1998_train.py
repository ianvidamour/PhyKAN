"""Match the 1,998-parameter PhyKAN benchmark with dense ReLU MLPs."""
import time
import numpy as np
import pandas as pd
import torch
from mlp1998.predict import build, ROOT
from robot_model import dataset
from tune2000_train import SCREEN, CONFIRM, STEPS
from tune2000_search import REPEAT

LAYOUTS = dict(two=[6,115,10,3], balanced=[6,25,33,26,3], taper=[6,36,27,24,3],
               front=[6,51,22,19,3], deep=[6,25,24,23,23,3])
DEFAULT = (.001,1.)
BASE = ('balanced',*DEFAULT)


def make_model(name,run):
    torch.manual_seed(81000+run)
    return build(LAYOUTS[name])


def initialise(name,cases):
    models = [make_model(name,r) for _,r in cases]
    return [torch.stack(layer).detach().cuda().requires_grad_()
            for layer in zip(*(model.parameters() for model in models))]


def forward(x,params):
    for i in range(0,len(params),2):
        if i:
            x = x.relu()
        x = torch.bmm(x,params[i].transpose(1,2))+params[i+1][:,None,:]
    return x


def rate(step,initial,decay):
    return initial*decay**((step+998)//1000)


def train(stage,name,initial,decay,cases):
    prefix = ROOT/f'{stage}_{name}_{initial}_{decay}'
    csv,pt = str(prefix)+'.csv',str(prefix)+'.pt'
    if (ROOT/(prefix.name+'.csv')).exists():
        state = torch.load(pt,map_location='cpu',weights_only=True)
        assert state['cases']==cases and state['steps']==STEPS and state['shape']==LAYOUTS[name]
        return pd.read_csv(csv)
    start = time.monotonic()
    params = initialise(name,cases)
    groups = [dataset(k,[r]) for k,r in cases]
    x,y,vx,vy = [torch.cat(arrays) for arrays in zip(*groups)]
    lr = torch.tensor(initial,device='cuda')
    opt = torch.optim.Adam(params,lr=lr,fused=True,capturable=True)
    rng = torch.Generator(device='cuda').manual_seed(1701)
    draws = torch.randint(12000,(STEPS,500),generator=rng,device='cuda')
    index = torch.zeros(1,dtype=torch.long,device='cuda')
    rows = []

    def step():
        opt.zero_grad(set_to_none=True)
        ids = draws.index_select(0,index)[0]
        index.add_(1)
        error = forward(x.index_select(1,ids),params)-y.index_select(1,ids)
        error.square().mean((1,2)).sum().backward()
        opt.step()

    @torch.no_grad()
    def measure(stop):
        assert index.item()==stop and all(opt.state[p]['step'].item()==stop for p in params)
        mse = (forward(vx,params)-vy).square().mean((1,2)).cpu().numpy()
        assert np.isfinite(mse).all()
        rows.append(pd.DataFrame(dict(stage=stage,name=name,initial=initial,decay=decay,
            noise=[k for k,_ in cases],run=[r for _,r in cases],steps=stop,lr=lr.item(),
            parameters=sum(p[0].numel() for p in params),validation=mse)))
        if stop==STEPS:
            print(prefix.name,np.exp(np.log(mse).mean()),round(time.monotonic()-start,1),flush=True)

    for n in range(1,4):
        lr.fill_(rate(n,initial,decay))
        step()
        if n==1:
            measure(n)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    previous = 3
    for stop in sorted({*range(1001,STEPS,1000),80000,STEPS}):
        value = rate(stop,initial,decay)
        assert value==rate(previous+1,initial,decay)
        lr.fill_(value)
        for _ in range(stop-previous):
            graph.replay()
        measure(stop)
        previous = stop
    torch.save(dict(name=name,shape=LAYOUTS[name],initial=initial,decay=decay,cases=cases,
                    steps=previous,params=[p.detach().cpu() for p in params]),pt)
    frame = pd.concat(rows,ignore_index=True)
    frame.to_csv(csv,index=False)
    return frame


if __name__=='__main__':
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        for name in LAYOUTS:
            train('screen',name,*DEFAULT,SCREEN)
