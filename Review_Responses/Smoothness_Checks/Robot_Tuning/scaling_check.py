"""Check the architecture grid against the unbatched PyTorch implementations."""
import torch
import pandas as pd
from scaling_train import (LAYOUTS, DEFAULT, ROOT, Batch, dataset, spec, parameters,
                           SCREEN, STEPS, rate, SWITCH)


def check(budget,family,index,mode):
    initial,decay = DEFAULT[family]
    info = dict(**spec(budget,family,index),initial=initial,decay=decay)
    net = Batch(info,SCREEN)
    ref = net.ref
    x,y,_,_ = dataset(.05,[0,1,2])
    x,y = x[:,:500],y[:,:500]
    a,b = x[0].cpu(),y[0].cpu()
    with torch.no_grad():
        out = net.predict(x,mode)[0].cpu()
        target = ref(a) if family=='mlp' else ref.forward(a,discrete=mode,input_sigmoid=False)[-1]
    net.update_grad(x,y,mode)
    if family=='mlp':
        (ref(a)-b).square().mean().backward()
    else:
        ref.train(a,b,lamda=1e-5,discrete=mode,input_sigmoid=False)
    actual = torch.cat([p.grad[0].flatten().cpu() for p in net.params])
    expected = torch.cat([p.grad.flatten() for p in parameters(ref,family)])
    return dict(budget=budget,family=family,layout=index,discrete=mode,
                prediction_max_error=(out-target).abs().max().item(),
                gradient_relative_error=((actual-expected).norm()/expected.norm()).item())


def scheduler():
    for family,values in [('phykan',[.97,.98,.99,.995]),('mlp',[.95,.97,.99,1.])]:
        for gamma in values:
            optimizer = torch.optim.Adam([torch.nn.Parameter(torch.ones(1))],lr=.02)
            sched = torch.optim.lr_scheduler.ExponentialLR(optimizer,gamma=gamma)
            for n in range(1,STEPS+1):
                if n==SWITCH+1 and family=='phykan':
                    optimizer.param_groups[0]['lr'] *= .3
                assert abs(rate(n,family,.02,gamma)-optimizer.param_groups[0]['lr'])<1e-12
                if (n-1)%1000==0:
                    optimizer.step()
                    sched.step()


if __name__=='__main__':
    torch.set_num_threads(2)
    scheduler()
    rows = []
    for budget in LAYOUTS:
        for family in DEFAULT:
            for i in range(5):
                for mode in ([False,True] if family=='phykan' else [False]):
                    rows.append(check(budget,family,i,mode))
            print(budget,family,flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT/'checks.csv',index=False)
    print(df.nlargest(5,'gradient_relative_error').to_string(index=False))
    assert df.prediction_max_error.max()<1e-5 and df.gradient_relative_error.max()<.001
