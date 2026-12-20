"""Verify independent MLP forwards, gradients, first Adam updates and decay timing."""
import numpy as np
import torch
from mlp1998_train import LAYOUTS, SCREEN, STEPS, initialise, make_model, forward, rate, dataset


def check(name):
    params = initialise(name,SCREEN)
    x,y,_,_ = dataset(.05,[0,1,2])
    x,y = x[:,:500],y[:,:500]
    pred = forward(x,params)
    opt = torch.optim.Adam(params,lr=.001,fused=True)
    (pred-y).square().mean((1,2)).sum().backward()
    opt.step()
    for i,(_,run) in enumerate(SCREEN):
        model = make_model(name,run)
        ref = torch.optim.Adam(model.parameters(),lr=.001)
        out = model(x[i].cpu())
        torch.testing.assert_close(pred[i].cpu(),out,rtol=1e-5,atol=2e-6)
        (out-y[i].cpu()).square().mean().backward()
        ref.step()
        for a,b in zip(params,model.parameters(),strict=True):
            torch.testing.assert_close(a.grad[i].cpu(),b.grad,rtol=1e-4,atol=2e-6)
            torch.testing.assert_close(a[i].cpu(),b,rtol=1e-4,atol=1e-5)
    print(name,sum(p.numel() for p in model.parameters()),'verified')


if __name__=='__main__':
    torch.set_num_threads(1)
    for name in LAYOUTS:
        check(name)
    for decay in (1.,.99,.97,.95):
        opt = torch.optim.Adam(make_model('balanced',0).parameters(),lr=.003)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(opt,gamma=decay)
        for step in range(1,STEPS+1):
            assert abs(rate(step,.003,decay)-opt.param_groups[0]['lr'])<1e-12
            if (step-1)%1000==0:
                opt.step()
                scheduler.step()
