"""Retrospective check on the screening fits after locking the confirmation analysis."""
import torch
import pandas as pd
from evaluate import score, HERE, STEPS

if __name__=='__main__':
    torch.set_num_threads(3)
    assert (HERE/'test.csv').exists()
    result = pd.concat([score('screen',name,.05,[0,1,2]) for name in ('original','wider')])
    result = result[result.steps==STEPS]
    result.to_csv(HERE/'selection_check.csv',index=False)
    for discrete in (False,True):
        subset = result[result.discrete==discrete]
        ranks = subset.pivot(index='run',columns='name',values=['validation','mse'])
        print(discrete, (ranks.validation.idxmin(axis=1)==ranks.mse.idxmin(axis=1)).sum())
