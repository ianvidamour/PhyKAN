"""Restore saved filters in the original CPU robot code and measure true-position error."""
import numpy as np
import pandas as pd
import torch

from robot_model import HERE, ROBOT, original
from confirm import SCREEN, LEVELS, RUNS, read, screen
from train import STEPS, rate


def load(name, noise):
    return torch.from_numpy(np.load(ROBOT/'Input_Data'/f'{name}_noise_k={noise}.npy')).float()


def restore(path, run):
    state = torch.load(path, weights_only=True, map_location='cpu')
    net = original(state['width'],state['depth'],81000+run)
    i = state['runs'].index(run)
    with torch.no_grad():
        for p, weights in zip(net.filter_params,state['filters'],strict=True):
            p.copy_(weights[i])
    return net


@torch.no_grad()
def score(folder, name, noise, runs, test=True):
    frame = read(folder,name,noise,runs)
    np.testing.assert_allclose(frame.lr, [rate(name,n) for n in frame.steps],rtol=1e-6)
    x = load('PreNoise_6a_joint_angles',noise)
    y = load('Noised_6a_effector_locations',noise)
    if test:
        truth = load('True_6a_effector_locations',noise)[15000:]
    rows = []
    for stop in (8000,80000,STEPS):
        suffix = '' if stop==STEPS else f'_{stop}'
        path = HERE/folder/f'{noise}_{name}{suffix}.pt'
        for run in runs:
            net = restore(path,run)
            assert torch.load(path,weights_only=True,map_location='cpu')['steps']==stop
            ids = np.random.RandomState(run).permutation(15000)[12000:]
            expected = frame[(frame.run==run)&(frame.steps==stop)].iloc[0]
            inputs = torch.cat((x[ids],x[15000:])) if test else x[ids]
            for discrete in (False,True):
                prediction = net.forward(inputs,discrete=discrete,input_sigmoid=False)[-1]
                validation = net.lossfn(prediction[:3000],y[ids]).item()
                gpu = expected.discrete_validation if discrete else expected.validation
                row = dict(name=name,noise=noise,run=run,steps=stop,discrete=discrete,
                           validation=validation,gpu_validation=gpu,
                           parameters=sum(p.numel() for p in net.filter_params))
                if test:
                    pred = prediction[3000:]
                    distance = (pred-truth).norm(dim=1)
                    row.update(mse=net.lossfn(pred,truth).item(),
                               median_distance=distance.quantile(.5).item(),
                               p95_distance=distance.quantile(.95).item())
                rows.append(row)
    return pd.DataFrame(rows)


def main():
    torch.set_num_threads(3)
    _, winner = screen()
    checked = pd.concat([score('screen',name,.05,[0,1,2],False) for name in SCREEN])
    checked.to_csv(HERE/'screen_check.csv',index=False)
    final = checked[(checked.steps==STEPS)&~checked.discrete]
    rank = np.log(final.validation).groupby(final.name).mean().drop('original')
    assert rank.idxmin()==winner
    paired = pd.concat([score('paired',name,.05,[0,1,2],False)
                        for name in ('original','late_decay')])
    paired.to_csv(HERE/'paired_check.csv',index=False)
    result = pd.concat([score('confirmation',name,k,RUNS)
                        for k in LEVELS for name in ('original',winner)])
    assert len(result)==108 and np.isfinite(result.mse).all()
    for data in (checked,paired,result):
        relative = (data.gpu_validation/data.validation-1).abs()
        print('Largest relative difference in validation MSE',relative.groupby(data.discrete).max())
        assert relative[~data.discrete].max()<.001
    result.to_csv(HERE/'test.csv',index=False)


if __name__=='__main__':
    main()
