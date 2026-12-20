"""Full-budget architecture and Adam schedule search for the six-axis benchmark."""
import time
import numpy as np
import pandas as pd
import torch

from robot_model import Robot, dataset, PhyKAN, LOW, HIGH, HERE
from train import SWITCH, STEPS

ROOT = HERE/'tune2000'
LAYOUTS = {'reference':([6,6,8,3],6), 'wide':([6,12,10,3],3),
           'balanced':([6,9,9,3],4), 'shallow':([6,12,3],6),
           'back':([6,9,14,3],3)}
DEFAULT = (.01,.99)
SCREEN = [(.05,r) for r in range(3)]
CONFIRM = [(k,r) for k in (.01,.05,.1) for r in (3,4,5)]


def original(name, run, initial, decay):
    shape,filters = LAYOUTS[name]
    torch.manual_seed(81000+run)
    model = PhyKAN(shape,filters,LOW,HIGH,lr=initial,lr_decay=decay)
    # The repository constructor accepts lr_decay but hard-codes gamma to 0.99.
    model.sched1 = torch.optim.lr_scheduler.ExponentialLR(model.filter_optim,gamma=decay)
    count = sum(p.numel() for p in model.filter_params)
    assert count==3*filters*sum(a*b for a,b in zip(shape,shape[1:]))<=2000
    return model


class SmallRobot(Robot):
    def __init__(self,name,cases,initial,decay):
        models = [original(name,r,initial,decay) for _,r in cases]
        self.ref = models[0]
        self.params = [torch.stack(layer).detach().cuda().requires_grad_()
                       for layer in zip(*(m.filter_params for m in models))]
        self.low,self.high = (torch.from_numpy(a).cuda() for a in (LOW,HIGH))


def rate(step,initial,decay):
    return initial*decay**((step+998)//1000)*(.3 if step>SWITCH else 1.)


def train(stage,name,initial,decay,cases):
    ROOT.mkdir(exist_ok=True)
    path = ROOT/f'{stage}_{name}_{initial}_{decay}'
    csv,pt = str(path)+'.csv',str(path)+'.pt'
    if (ROOT/(path.name+'.csv')).exists():
        state = torch.load(pt,map_location='cpu',weights_only=True)
        assert state['cases']==cases and state['steps']==STEPS
        return pd.read_csv(csv)
    start = time.monotonic()
    net = SmallRobot(name,cases,initial,decay)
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
        net.backward(x.index_select(1,ids),y.index_select(1,ids),discrete)
        opt.step()

    @torch.no_grad()
    def measure(stop):
        assert index.item()==stop and all(opt.state[p]['step'].item()==stop for p in net.params)
        def val(mode):
            return (net.forward(vx,mode)[-1]-vy).square().mean((1,2)).cpu().numpy()
        a,b = val(False),val(True)
        assert np.isfinite(a).all() and np.isfinite(b).all()
        rows.append(pd.DataFrame(dict(stage=stage,name=name,initial=initial,decay=decay,
            noise=[k for k,_ in cases],run=[r for _,r in cases],steps=stop,lr=lr.item(),
            parameters=sum(p[0].numel() for p in net.params),validation=a,discrete_validation=b)))
        if stop in (SWITCH,STEPS):
            print(path.name,stop,np.exp(np.log(a).mean()),round(time.monotonic()-start,1),flush=True)

    previous = 0
    for discrete,end in ((False,SWITCH),(True,STEPS)):
        for _ in range(3):
            previous += 1
            lr.fill_(rate(previous,initial,decay))
            step(discrete)
            if (previous-1)%1000==0:
                measure(previous)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step(discrete)
        for stop in [*range((previous//1000+1)*1000+1,end,1000),end]:
            value = rate(stop,initial,decay)
            assert value==rate(previous+1,initial,decay)
            lr.fill_(value)
            for _ in range(stop-previous):
                graph.replay()
            measure(stop)
            previous = stop
    torch.save(dict(name=name,initial=initial,decay=decay,cases=cases,steps=previous,
                    filters=[p.detach().cpu() for p in net.params]),pt)
    frame = pd.concat(rows,ignore_index=True)
    frame.to_csv(csv,index=False)
    return frame


if __name__=='__main__':
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        for name in LAYOUTS:
            train('screen',name,*DEFAULT,SCREEN)
