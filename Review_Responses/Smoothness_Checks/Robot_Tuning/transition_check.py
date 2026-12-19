"""Check endpoint equivalence, including the stability penalty and its derivatives."""
import torch
import numpy as np
from transition_train import Transition, WIDTHS, SOURCE, RUNS, dataset, schedule


def check(width):
    model = Transition(width,2,[81000+r for r in RUNS])
    state = torch.load(SOURCE/f'{width}_0.01/branch.pt',weights_only=True)
    with torch.no_grad():
        for p,q in zip(model.params,state['filters'],strict=True):
            p.copy_(q)
    x,y,_,_ = dataset(.01,RUNS)
    x,y = x[:,:500], y[:,:500]

    def run(mode):
        for p in model.params:
            p.grad = None
        with torch.no_grad():
            out = model.forward(x,mode)
        loss,stability = model.backward(x,y,mode)
        return [*out,loss,stability,*[p.grad.clone() for p in model.params]]

    for mode in (False,True):
        source = run(mode)
        blend = run(torch.tensor(float(mode),device='cuda'))
        for a,b in zip(source,blend,strict=True):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        print(width,mode,'exact endpoint match')
    half = run(torch.tensor(.5,device='cuda'))
    assert all(t.isfinite().all() for t in half)


if __name__=='__main__':
    assert schedule('ramp').sum()==schedule('delayed').sum()==15000
    np.testing.assert_allclose(schedule('ramp')[[0,4999,9999,10000]],[.00005,.49995,.99995,1.])
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        for width in WIDTHS:
            check(width)
