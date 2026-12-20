"""Paired equal-count MLP and PhyKAN training under three caps."""
import time
import numpy as np
import pandas as pd
import torch
from scaling.predict import ROOT, build, parameters
from robot_model import Robot, dataset, LOW, HIGH
from mlp1998_train import forward as mlp_forward
from tune2000_train import SCREEN, CONFIRM, STEPS, SWITCH
from tune2000_search import REPEAT

# Hidden widths and uniform filter counts. MLP biases count towards the cap.
LAYOUTS = {
    5000:dict(phykan=[([13,10],7),([34,17],2),([20,31],2),([17,20,17],2),([10,10,6],7)],
              mlp=[[41,49,50],[53,51,34],[81,37,34],[40,39,38,38],[77,35,30,19]]),
    10000:dict(phykan=[([10,10,11],11),([15,23,26],3),([19,28,15],3),([25,25,12],3),([13,9,9],11)],
               mlp=[[68,75,55],[80,57,79],[112,60,38],[54,58,52,60],[109,57,41,13]]),
    20000:dict(phykan=[([21,20],11),([53,34],3),([37,50],3),([29,32,32],3),([19,28,15],6)],
               mlp=[[90,105,90],[103,106,75],[159,82,67],[80,79,80,79],[156,79,58,30]])}
DEFAULT = dict(phykan=(.01,.99),mlp=(.001,1.))


def spec(budget,family,layout):
    entry = LAYOUTS[budget][family][layout]
    hidden,f = entry if family=='phykan' else (entry,0)
    shape = [6,*hidden,3]
    count = sum(3*f*a*b if f else (a+1)*b for a,b in zip(shape,shape[1:]))
    assert count==budget//3*3, (budget,family,shape,count)
    return dict(shape=shape,filters=f,count=count,family=family)


class Batch(Robot):
    def __init__(self,info,cases):
        self.family = info['family']
        models = []
        for k,run in cases:
            torch.manual_seed(81000+run)
            model = build(self.family,info['shape'],info['filters'],info['initial'],info['decay'])
            assert sum(p.numel() for p in parameters(model,self.family))==info['count']
            models.append(model)
        self.ref = models[0]
        self.params = [torch.stack(layer).detach().cuda().requires_grad_()
                       for layer in zip(*(parameters(m,self.family) for m in models))]
        if self.family=='phykan':
            self.low,self.high = (torch.from_numpy(a).cuda() for a in (LOW,HIGH))

    def predict(self,x,discrete=False):
        if self.family=='mlp':
            return mlp_forward(x,self.params)
        return self.forward(x,discrete)[-1]

    def update_grad(self,x,y,discrete):
        if self.family=='mlp':
            (self.predict(x)-y).square().mean((1,2)).sum().backward()
        else:
            self.backward(x,y,discrete)


def rate(n,family,initial,decay):
    return initial*decay**((n+998)//1000)*(.3 if family=='phykan' and n>SWITCH else 1.)


def train(budget,family,stage,config,cases):
    layout,initial,decay = config
    info = dict(**spec(budget,family,layout),initial=initial,decay=decay,layout=layout)
    folder = ROOT/f'{budget}_{family}'
    folder.mkdir(exist_ok=True)
    stem = f'{stage}_{layout}_{initial}_{decay}'
    csv,pt = folder/(stem+'.csv'), folder/(stem+'.pt')
    if csv.exists() and pt.exists():
        state = torch.load(pt,map_location='cpu',weights_only=True)
        assert state['cases']==cases and state['steps']==STEPS
        assert all(state[key]==v for key,v in info.items())
        return pd.read_csv(csv)
    start = time.monotonic()
    net = Batch(info,cases)
    groups = [dataset(k,[r]) for k,r in cases]
    x,y,vx,vy = [torch.cat(arrays) for arrays in zip(*groups)]
    lr = torch.tensor(initial,device='cuda')
    opt = torch.optim.Adam(net.params,lr=lr,fused=True,capturable=True)
    rng = torch.Generator(device='cuda').manual_seed(1701)
    draws = torch.randint(12000,(STEPS,500),generator=rng,device='cuda')
    index = torch.zeros(1,dtype=torch.long,device='cuda')
    rows = []

    def step(discrete):
        opt.zero_grad(set_to_none=True)
        ids = draws.index_select(0,index)[0]
        index.add_(1)
        net.update_grad(x.index_select(1,ids),y.index_select(1,ids),discrete)
        opt.step()

    @torch.no_grad()
    def measure(stop):
        assert index.item()==stop and all(opt.state[p]['step'].item()==stop for p in net.params)
        # Limit validation memory for the largest architectures.
        def val(mode):
            return torch.cat([(net.predict(a,mode)-b).square() for a,b in
                              zip(vx.split(500,1),vy.split(500,1))],1).mean((1,2)).cpu().numpy()
        a = val(False)
        b = val(True) if family=='phykan' else a
        assert np.isfinite(a).all() and np.isfinite(b).all()
        rows.append(pd.DataFrame(dict(stage=stage,layout=layout,initial=initial,decay=decay,
            noise=[k for k,_ in cases],run=[r for _,r in cases],steps=stop,lr=lr.item(),
            parameters=info['count'],validation=a,discrete_validation=b if family=='phykan' else np.nan)))
        if stop in (1001,SWITCH,STEPS):
            print(folder.name,stem,stop,np.exp(np.log(a).mean()),round(time.monotonic()-start,1),flush=True)

    previous = 0
    phases = [(False,SWITCH),(True,STEPS)] if family=='phykan' else [(False,STEPS)]
    for discrete,end in phases:
        for _ in range(3):
            previous += 1
            lr.fill_(rate(previous,family,initial,decay))
            step(discrete)
            if (previous-1)%1000==0:
                measure(previous)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step(discrete)
        stops = sorted(set(range((previous//1000+1)*1000+1,end,1000)) |
                       {v for v in (SWITCH,end) if previous<v<=end})
        for stop in stops:
            value = rate(stop,family,initial,decay)
            assert value==rate(previous+1,family,initial,decay)
            lr.fill_(value)
            for _ in range(stop-previous):
                graph.replay()
            measure(stop)
            previous = stop
    torch.save(dict(**info,cases=cases,steps=previous,weights=[p.detach().cpu() for p in net.params]),pt)
    frame = pd.concat(rows,ignore_index=True)
    frame.to_csv(str(csv)+'.tmp',index=False)
    (folder/(csv.name+'.tmp')).replace(csv)
    return frame
