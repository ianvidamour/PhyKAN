"""Choose the challenger only from final continuous validation MSE."""
import numpy as np
import pandas as pd
import torch
from train import run, HERE, STEPS

SCREEN = ('original','late_decay','wider')
LEVELS = (.01,.05,.1)
RUNS = [3,4,5]


def read(folder, name, noise, runs):
    frame = pd.read_csv(HERE/folder/f'{noise}_{name}.csv')
    assert frame.name.eq(name).all() and frame.noise.eq(noise).all()
    assert not frame.duplicated(['run','steps']).any()
    expected = set(range(1,STEPS,1000)) | {8000,40000,70000,80000,STEPS}
    assert set(frame.run)==set(runs)
    assert all(set(g.steps)==expected for _,g in frame.groupby('run'))
    assert frame.discrete_training.eq(frame.steps>80000).all()
    return frame


def screen():
    data = pd.concat([read('screen',n,.05,range(3)) for n in SCREEN], ignore_index=True)
    scores = data[data.steps==STEPS].pivot(index='run', columns='name', values='validation')
    ranking = np.exp(np.log(scores).mean()).sort_values()
    return data, ranking.drop('original').index[0]


if __name__=='__main__':
    torch.set_num_threads(1)
    data, winner = screen()
    print('Selected', winner,flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        for k in LEVELS:
            for name in ('original',winner):
                run(name,k,RUNS,HERE/'confirmation')
