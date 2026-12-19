"""Replay one full abrupt control in the interpolation code at alpha = 1."""
import torch
import pandas as pd
from transition_train import SOURCE,ROOT,train


if __name__=='__main__':
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(12,.01,'abrupt')
    replay = ROOT/'12_0.01'/'abrupt'
    old = SOURCE/'12_0.01'/'0.3'
    a = torch.load(str(replay)+'.pt',weights_only=True,map_location='cpu')
    b = torch.load(str(old)+'.pt',weights_only=True,map_location='cpu')
    for p,q in zip(a['filters'],b['filters'],strict=True):
        print('Maximum parameter difference', (p-q).abs().max().item())
    cols = ['run','steps','validation','discrete_validation']
    before = pd.read_csv(str(old)+'.csv')[cols]
    after = pd.read_csv(str(replay)+'.csv')[cols]
    print('Identical logged rows',len(before.merge(after)),'of',len(before))
