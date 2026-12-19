"""Full 100,000-step forward runs. Validation and test use the original continuous readout."""
import time
import sys

import numpy as np
import pandas as pd
import torch

from robot_model import HERE, Robot, dataset

CASES = dict(original=(12,2), late_decay=(12,2), wider=(15,2), narrow=(8,2), one_layer=(12,1))
STEPS = 100000
SWITCH = 80000


def rate(name, step):
    # The original calls sched1.step() after updates 1, 1001, ... .
    decay_count = (step+998)//1000
    multiplier = 1.
    if name=='late_decay':
        multiplier = .1 if step>70000 else .3 if step>40000 else 1.
    return .01*.99**decay_count*multiplier


def run(name, noise, runs, directory, shared=False):
    width,depth = CASES[name]
    directory.mkdir(exist_ok=True)
    csv = directory/f'{noise}_{name}.csv'
    pt = directory/f'{noise}_{name}.pt'
    if csv.exists() and pt.exists():
        return
    start = time.monotonic()
    net = Robot(width,depth,[81000+r for r in runs])
    x,y,vx,vy = dataset(noise,runs)
    lr = torch.tensor(.01,device='cuda')
    opt = torch.optim.Adam(net.params,lr=lr,fused=True,capturable=True)
    rng = torch.Generator(device='cuda').manual_seed(1701)
    draws = torch.randint(12000,(STEPS,500),generator=rng,device='cuda')
    index = torch.zeros(1,dtype=torch.long,device='cuda')

    def step(discrete):
        opt.zero_grad(set_to_none=True)
        ids = draws.index_select(0,index)[0]
        index.add_(1)
        loss,stability = net.backward(x.index_select(1,ids),y.index_select(1,ids),discrete)
        opt.step()
        return loss,stability

    rows = []
    def measure(stop,discrete,loss,stability):
        with torch.no_grad():
            assert index.item()==stop==int(opt.state[net.params[0]]['step'].item())
            def val(mode):
                return (net.forward(vx,mode)[-1]-vy).square().mean((1,2)).cpu().numpy()
            continuous, quantised = val(False),val(True)
            assert np.isfinite(continuous).all() and np.isfinite(quantised).all()
            q = net.ref.sig(net.params[-1])
            saturation = ((q<.01)|(q>.99)).float().flatten(1).mean(1).cpu().numpy()
            rows.append(pd.DataFrame(dict(name=name,noise=noise,run=runs,steps=stop,
                discrete_training=discrete,lr=lr.item(),validation=continuous,
                discrete_validation=quantised,saturation=saturation,
                mean_batch_loss=loss.item()/len(runs),mean_stability=stability.item()/len(runs))))
        if stop in (1,1001,8000,STEPS) or stop%10000==0:
            print(name,noise,stop,round(time.monotonic()-start,1),flush=True)
            pd.concat(rows).to_csv(directory/f'{noise}_{name}.progress',index=False)
        if stop in (8000,SWITCH,STEPS):
            state = dict(runs=runs,steps=stop,width=width,depth=depth,
                         filters=[p.detach().cpu() for p in net.params])
            torch.save(state,pt if stop==STEPS else directory/f'{noise}_{name}_{stop}.pt')

    previous = 0
    if shared and name=='late_decay':
        # Reuse the exact optimiser and filter state before the rate change.
        checkpoint = torch.load(directory/f'{noise}_branch.pt', weights_only=True)
        previous = checkpoint['step']
        assert previous==40000 and checkpoint['runs']==runs
        with torch.no_grad():
            for p,v in zip(net.params,checkpoint['filters'],strict=True):
                p.copy_(v)
        opt.load_state_dict(checkpoint['adam'])
        lr = opt.param_groups[0]['lr']
        index.fill_(previous)
        assert int(opt.state[net.params[0]]['step'].item())==previous
        assert torch.equal(draws[previous:previous+10],checkpoint['next_draws'])
        earlier = pd.read_csv(directory/f'{noise}_original.csv',float_precision='round_trip')
        rows.append(earlier[earlier.steps<=previous].assign(name=name))
        import shutil
        shutil.copyfile(directory/f'{noise}_original_8000.pt',directory/f'{noise}_late_decay_8000.pt')
    for discrete, end in ((False,SWITCH),(True,STEPS)):
        # Warm-up updates are part of the budget. Capture itself executes no update.
        for _ in range(3):
            previous += 1
            lr.fill_(rate(name,previous))
            loss,stability = step(discrete)
            if (previous-1)%1000==0:
                measure(previous,discrete,loss,stability)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            loss,stability = step(discrete)
        stops = sorted(set(range((previous//1000+1)*1000+1,end,1000)) |
                       {v for v in (8000,40000,70000,end) if previous<v<=end})
        for stop in stops:
            lr.fill_(rate(name,previous+1))
            assert rate(name,stop)==rate(name,previous+1)
            for _ in range(stop-previous):
                graph.replay()
            previous = stop
            measure(stop,discrete,loss,stability)
            if shared and name=='original' and stop==40000:
                torch.save(dict(step=stop,runs=runs,adam=opt.state_dict(),
                                filters=[p.detach() for p in net.params],
                                next_draws=draws[stop:stop+10].clone()),directory/f'{noise}_branch.pt')
    (directory/f'{noise}_{name}.progress').replace(csv)


if __name__=='__main__':
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        for name in sys.argv[1:] or ['original','late_decay','wider']:
            run(name,.05,[0,1,2],HERE/'screen')
