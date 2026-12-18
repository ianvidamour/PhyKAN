"""Compare continuous and discrete values, gradients and double backprop with the source."""
import torch
from robot_model import Robot, dataset, nearest


def check(width, depth, discrete):
    runs = [0,1]
    net = Robot(width,depth,[81200,81201])
    x,y,_,_ = dataset(.05,runs)
    x,y = x[:,:500], y[:,:500]
    ref = net.ref
    out = ref.forward(x[0].cpu(),discrete=discrete,input_sigmoid=False)
    mse = ref.lossfn(out[-1],y[0].cpu())
    base = mse+1e-5*ref.penalty(out)
    gradients = torch.autograd.grad(base,ref.filter_params,create_graph=True)
    stability = sum(g.abs().sum()*1e-5 for g in gradients)
    (base+stability).backward()
    for actual,target in zip(net.forward(x,discrete),out):
        torch.testing.assert_close(actual[0].cpu(),target,atol=6e-6,rtol=2e-5)
    first = torch.autograd.grad(net.loss(x,y,discrete).sum(),net.params)
    for a,b in zip(first,gradients):
        torch.testing.assert_close(a[0].cpu(),b,atol=2e-6,rtol=2e-4)
    net.backward(x,y,discrete)
    for a,b in zip(net.params,ref.filter_params):
        torch.testing.assert_close(a.grad[0].cpu(),b.grad,atol=2e-6,rtol=2e-4)
    print('verified',width,depth,discrete,flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    for discrete in (False,True):
        check(12,2,discrete)
        check(8,1,discrete)
