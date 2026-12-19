"""Independent checks of the original penalty, scheduler and full-width batches."""
import numpy as np
import torch
from robot_model import Robot, dataset, original, nearest
from train import rate, HERE, STEPS
from verify import check


def check_scheduler():
    ref = original(12,2,81000)
    for step in range(1,STEPS+1):
        np.testing.assert_allclose(rate('original',step),ref.filter_optim.param_groups[0]['lr'],
                                   rtol=1e-12)
        if (step-1)%1000==0:
            ref.filter_optim.step()
            ref.sched1.step()


def check_capture():
    # A constant gradient yields a change equal to the current Adam learning rate.
    p = torch.tensor([1.],device='cuda',requires_grad=True)
    lr = torch.tensor(.01,device='cuda')
    opt = torch.optim.Adam([p],lr=lr,fused=True,capturable=True)
    p.grad = torch.ones_like(p)
    for _ in range(3):
        opt.step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        opt.step()
    for step in (40000,40001,70001,80001,99999):
        value = rate('late_decay',step)
        lr.fill_(value)
        before = p.item()
        graph.replay()
        np.testing.assert_allclose(before-p.item(),value,atol=1e-7)


def check_learned():
    # Compare each member with an independent CPU call, including the gradient penalty.
    net = Robot(15,2,[81000,81001,81002])
    state = torch.load(HERE/'screen/0.05_wider.pt',map_location='cpu',weights_only=True)
    with torch.no_grad():
        for p,q in zip(net.params,state['filters'],strict=True):
            p.copy_(q)
    x,y,_,_ = dataset(.05,[0,1,2])
    x,y = x[:,:500], y[:,:500]
    for discrete in (False,True):
        for p in net.params:
            p.grad = None
        net.backward(x,y,discrete)
        for i in range(3):
            ref = original(15,2,81000+i)
            with torch.no_grad():
                for p,q in zip(ref.filter_params,state['filters'],strict=True):
                    p.copy_(q[i])
            ref.train(x[i].cpu(),y[i].cpu(),lamda=1e-5,discrete=discrete,input_sigmoid=False)
            actual = torch.cat([p.grad[i].cpu().flatten() for p in net.params])
            expected = torch.cat([p.grad.flatten() for p in ref.filter_params])
            print('Learned gradient relative norm error',discrete,i,
                  ((actual-expected).norm()/expected.norm()).item())
    for grid in (net.high,net.low):
        v = torch.linspace(4000,360000,500,device='cuda')
        exact = grid[(grid-v[:,None]).abs().argmin(1)]
        torch.testing.assert_close(nearest(v,grid),exact.float())


if __name__=='__main__':
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        check_scheduler()
        check_capture()
        for discrete in (False,True):
            check(12,2,discrete)
            check(15,2,discrete)
        check_learned()
