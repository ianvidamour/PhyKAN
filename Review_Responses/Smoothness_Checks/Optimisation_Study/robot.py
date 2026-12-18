"""Validate a staged tuning recipe on noisy six-axis robot forward kinematics."""
from collections import defaultdict
from itertools import product

import numpy as np
import pandas as pd
import torch

from banks import ROOT, HERE, GAMMAS, Banks, Batch

DATA = ROOT.parents[1]/'Six_axis_Robot_Noised'/'Input_Data'
RUNS = range(5)
STEPS = (250,500,1000,2000,3000,4000)
KEYS = ['run','width','depth','gamma','scale','lr']


def load(name, noise=.1):
    return torch.from_numpy(np.load(DATA/f'{name}_noise_k={noise}.npy')).float().cuda()


def inputs(noise=.1):
    x = load('PreNoise_6a_joint_angles',noise)
    y = load('Noised_6a_effector_locations',noise)
    assert x.shape==(20000,6) and y.shape==(20000,3)
    splits = []
    for run in RUNS:
        ids = np.random.RandomState(run).permutation(15000)
        train, val = ids[:12000], ids[12000:]
        mean, sd = y[train].mean(0), y[train].std(0, unbiased=False)
        splits.append((x[train], (y[train]-mean)/sd, x[val], y[val], mean, sd))
    return splits, x[15000:]


def model(key):
    run, width, depth, gamma, scale, lr = key
    return Banks([6]+[int(width)]*int(depth)+[3],6,81000+int(run),gamma,scale)


def fit_group(keys, splits, states, stops=STEPS):
    x, y, vx, vy, centre, sd = [torch.stack(parts) for parts in zip(*(splits[k[0]] for k in keys))]
    batch = Batch([model(k) for k in keys],keys[0][-1])
    records = []
    best = np.full(len(keys),np.inf)
    for step in batch.train(x,y,stops,batch_size=500):
        with torch.no_grad():
            train, stats, outside = batch.predict(x)
            pred = batch.predict(vx,stats)[0]*sd[:,None]+centre[:,None]
            validation = (pred-vy).square().mean((1,2)).cpu().numpy()
            train_loss = ((train-y)*sd[:,None]).square().mean((1,2))
            assert np.isfinite(validation).all()
            df = pd.DataFrame(keys, columns=KEYS)
            df['steps'] = step
            df['train'] = train_loss.cpu().numpy()
            df['validation'] = validation
            df['saturation'] = batch.saturation().cpu().numpy()
            df['outside'] = outside.mean(1).cpu().numpy()
            records.append(df)
            for i in np.flatnonzero(validation < best):
                best[i] = validation[i]
                states[keys[i]] = dict(filters=[v[i].cpu().clone() for v in batch.params.values()],
                                       stats=[(m[i].cpu(),v[i].cpu()) for m,v in stats],
                                       centre=centre[i].cpu(), sd=sd[i].cpu(), steps=step)
    return pd.concat(records, ignore_index=True)


def select(frame):
    return frame.loc[frame.groupby('run').validation.idxmin()]


def tune(splits):
    states, records = {}, []
    def stage(name, keys):
        groups = defaultdict(list)
        for key in keys:
            run, width, depth, gamma, scale, lr = key
            groups[width,depth,lr].append(key)
        for group, jobs in groups.items():
            print(name,group,len(jobs),flush=True)
            records.append(fit_group(jobs,splits,states).assign(stage=name))
        frame = pd.concat(records,ignore_index=True)
        frame.to_csv(HERE/'robot_validation.csv',index=False)
        return select(frame)[KEYS].itertuples(index=False,name=None)

    best = stage('layout', product(RUNS,(2,4,8),(1,),GAMMAS,(1.,),(.01,)))
    best = stage('scale', [(*k[:4],s,.01) for k in best for s in (2.,4.)])
    best = stage('rate', [(*k[:5],lr) for k in best for lr in (.003,.03)])
    stage('depth', [(r,w,2,g,s,lr) for r,w,d,g,s,lr in best])
    return pd.concat(records,ignore_index=True), states


def choices(frame):
    first = frame[frame.stage=='layout']
    raw = first[first.gamma==0]
    layout = select(first)
    matched = raw.merge(layout[['run','width']], on=['run','width'])
    groups = dict(baseline=select(raw[raw.width==4]), matched=select(matched),
                  layout=layout, scale=select(frame[frame.stage.isin(['layout','scale'])]),
                  rate=select(frame[frame.stage!='depth']), recipe=select(frame))
    return pd.concat([v.assign(rule=k) for k,v in groups.items()],ignore_index=True)


@torch.no_grad()
def restore(key, state, x):
    net = model(key).cuda()
    for parameter, saved in zip(net.base.filter_params,state['filters'],strict=True):
        parameter.copy_(saved)
    stats = [(m.cuda(),v.cuda()) for m,v in state['stats']]
    return net(x,stats)[0]*state['sd'].cuda()+state['centre'].cuda()


@torch.no_grad()
def evaluate(chosen, states, splits, test_x, noise=.1, dest='robot_test.csv'):
    # The locked set of weights and statistics is selected without clean test coordinates.
    truth = load('True_6a_effector_locations',noise)[15000:]
    scores = {}
    for row in chosen.itertuples():
        key = tuple(getattr(row,k) for k in KEYS)
        if key in scores:
            continue
        state = states[key]
        assert row.steps == state['steps']
        vx, vy = splits[row.run][2:4]
        val = (restore(key,state,vx)-vy).square().mean().item()
        np.testing.assert_allclose(val,row.validation,rtol=1e-4)
        err = restore(key,state,test_x)-truth
        distances = err.norm(dim=1)
        scores[key] = (err.square().mean().item(),distances.median().item(),
                       torch.quantile(distances,.95).item())
    output = chosen.copy()
    output[['mse','median_distance','p95_distance']] = [
        scores[k] for k in chosen[KEYS].itertuples(index=False,name=None)]
    output.to_csv(HERE/dest, index=False)


if __name__=='__main__':
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        splits, test_x = inputs()
        frame, states = tune(splits)
        chosen = choices(frame)
        torch.save(states,HERE/'robot_states.pt')
        evaluate(chosen,states,splits,test_x)
