"""Additional same-state schedule check with a checkpoint immediately before divergence."""
import torch
from train import HERE, run
from confirm import read

if __name__=='__main__':
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        for name in ('original','late_decay'):
            run(name,.05,[0,1,2],HERE/'paired',shared=True)
    a,b = [read('paired',name,.05,range(3)) for name in ('original','late_decay')]
    keep = a.steps<=40000
    assert (a.loc[keep,'validation']==b.loc[keep,'validation']).all()
