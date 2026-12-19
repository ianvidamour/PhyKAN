"""Diagnose numerical reproducibility with independent CUDA graphs and identical seeds."""
from robot_model import Robot,dataset
from train import rate
import torch

def trace():
    model = Robot(12,2,[81000,81001,81002])
    x,y,_,_ = dataset(.05,[0,1,2])
    rng = torch.Generator(device='cuda').manual_seed(1701)
    draws = torch.randint(12000,(100000,500),generator=rng,device='cuda')[:1001].clone()
    lr = torch.tensor(.01,device='cuda')
    opt = torch.optim.Adam(model.params,lr=lr,fused=True,capturable=True)
    index = torch.zeros(1,dtype=torch.long,device='cuda')
    def copy():
        return torch.cat([p.detach().reshape(-1) for p in model.params]).cpu()
    def step():
        opt.zero_grad(set_to_none=True)
        ids = draws.index_select(0,index)[0]
        index.add_(1)
        model.backward(x.index_select(1,ids),y.index_select(1,ids),False)
        opt.step()
    record = [copy()]
    for i in range(3):
        lr.fill_(rate('original',i+1))
        step()
        record.append(copy())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    for i in range(4,1002):
        graph.replay()
        if i in (4,5,10,50,100,500,1001):
            record.append(copy())
    return draws.cpu(),torch.stack(record)


if __name__=='__main__':
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        draws,values = trace()
        for i in range(2):
            ids,other = trace()
            assert torch.equal(draws,ids) and torch.equal(values[0],other[0])
            print('Maximum absolute parameter difference at steps 0,1,2,3,4,5,10,50,100,500,1001')
            print((values-other).abs().amax(1).tolist())
