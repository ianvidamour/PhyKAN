"""Locate the first difference in discrete choices in the width-15 control replay."""
import torch
import pandas as pd
from switch_train import RUNS, Robot, ROOT, SWITCH, STEPS, dataset, rate
from evaluate import restore


def choices(ref, p):
    gain,low,high = ref.sig(p).unbind(-1)
    gain = 3*(gain-.5)
    gain = torch.where(gain==0,.01,gain)
    result = [gain.round(decimals=2).cpu()]
    for v,grid in zip((low,high),(ref.low_pass_lookup,ref.high_pass_lookup)):
        fc = 10**(3.65+1.9*v)
        result.append((grid.to(p.device)-fc[...,None]).abs().argmin(-1).cpu())
    return result


@torch.no_grad()
def differences(net, cpu):
    counts = torch.zeros(3,dtype=torch.long)
    for p,q in zip(net.params,cpu.filter_params):
        for i,(a,b) in enumerate(zip(choices(cpu,p[0]),choices(cpu,q))):
            counts[i] += (a!=b).sum()
    return counts.tolist()


def trace():
    folder = ROOT/'15_0.01'
    path = folder/'branch.pt'
    state = torch.load(path,weights_only=True)
    net = Robot(15,2,[81000+r for r in RUNS])
    cpu = restore(path,RUNS[0])
    x,y,vx,vy = dataset(.01,RUNS)
    opt = torch.optim.Adam(net.params,lr=torch.tensor(.01,device='cuda'),fused=True,capturable=True)
    opt.load_state_dict(state['adam'])
    for i,(p,q) in enumerate(zip(net.params,cpu.filter_params)):
        p.data.copy_(state['filters'][i])
        saved = state['adam']['state'][i]
        cpu.filter_optim.state[q] = dict(step=saved['step'].cpu(),
            exp_avg=saved['exp_avg'][0].cpu(),exp_avg_sq=saved['exp_avg_sq'][0].cpu())
    rng = torch.Generator(device='cuda').manual_seed(1701)
    draws = torch.randint(12000,(STEPS,500),generator=rng,device='cuda')
    log = pd.read_csv(folder/'1.0.csv')
    ref = log[log.run==RUNS[0]].set_index('steps')
    rows = []
    for n in range(1,11):
        step = SWITCH+n
        g,l,h = differences(net,cpu)
        opt.param_groups[0]['lr'].fill_(rate('original',step))
        cpu.filter_optim.param_groups[0]['lr'] = rate('original',step)
        ids = draws[step-1]
        bx,by = x.index_select(1,ids),y.index_select(1,ids)
        opt.zero_grad(set_to_none=True)
        net.backward(bx,by,True)
        opt.step()
        cpu.train(bx[0].cpu(),by[0].cpu(),lamda=1e-5,discrete=True,input_sigmoid=False)
        with torch.no_grad():
            a = (net.forward(vx,False)[-1]-vy).square().mean((1,2))[0].item()
            b = cpu.lossfn(cpu.forward(vx[0].cpu(),input_sigmoid=False)[-1],vy[0].cpu()).item()
        rows.append(dict(step=step,gains=g,low=l,high=h,eager=a,cpu=b,logged=ref.validation.get(step)))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(folder/'trace.csv',index=False)


if __name__=='__main__':
    torch.set_num_threads(3)
    with torch.cuda.stream(torch.cuda.Stream()):
        trace()
