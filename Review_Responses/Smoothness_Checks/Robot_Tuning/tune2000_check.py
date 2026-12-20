"""Compare each layout with repository training on a shared batch in both modes."""
import torch
import numpy as np
from tune2000_train import SmallRobot, SCREEN, LAYOUTS, dataset, rate, STEPS


def check(name):
    net = SmallRobot(name,SCREEN,.02,.97)
    x,y,_,_ = dataset(.05,[0,1,2])
    x,y = x[:,:500], y[:,:500]
    ref = net.ref
    for discrete in (False,True):
        for p,q in zip(net.params,ref.filter_params):
            p.grad = None
            with torch.no_grad():
                q.copy_(p[0])
        with torch.no_grad():
            source = ref.forward(x[0].cpu(),discrete=discrete,input_sigmoid=False)
            for a,b in zip(net.forward(x,discrete),source,strict=True):
                torch.testing.assert_close(a[0].cpu(),b,atol=6e-6,rtol=2e-5)
        net.backward(x,y,discrete)
        ref.train(x[0].cpu(),y[0].cpu(),lamda=1e-5,discrete=discrete,input_sigmoid=False)
        for a,b in zip(net.params,ref.filter_params,strict=True):
            torch.testing.assert_close(a.grad[0].cpu(),b.grad,atol=2e-6,rtol=2e-4)
    print(name, sum(p.numel() for p in ref.filter_params),'verified')
    for step in range(1,STEPS+1):
        expected = ref.filter_optim.param_groups[0]['lr']*(.3 if step>80000 else 1.)
        assert abs(rate(step,.02,.97)-expected)<1e-12
        if (step-1)%1000==0:
            ref.sched1.step()


if __name__=='__main__':
    torch.set_num_threads(1)
    for name in LAYOUTS:
        check(name)
