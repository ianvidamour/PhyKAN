"""Exploratory validation-only check for capacity and training budget limits."""
import pandas as pd
import torch
from robot import HERE, inputs, fit_group, STEPS, RUNS

if __name__=='__main__':
    torch.set_num_threads(1)
    frames = []
    with torch.cuda.stream(torch.cuda.Stream()):
        splits, _ = inputs()
        for width in (8,12):
            print('Raw 2L',width,flush=True)
            keys = [(r,width,2,0.,1.,.01) for r in RUNS]
            frames.append(fit_group(keys,splits,{},STEPS+(6000,8000)))
        pd.concat(frames).to_csv(HERE/'robot_extension.csv',index=False)
