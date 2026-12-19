"""Validate all branch histories, then rescore unblended endpoints in the CPU model."""
from hashlib import sha256
import numpy as np
import pandas as pd
import torch

from transition_train import (ROOT, SOURCE, RUNS, WIDTHS, LEVELS, SWITCH, STEPS,
                              FACTOR, ARMS, rate, schedule)
from evaluate import load, restore


def files(width,noise,arm):
    group = f'{width}_{noise}'
    prefix = SOURCE/group/str(FACTOR) if arm=='archive' else ROOT/group/arm
    return str(prefix)+'.csv', str(prefix)+'.pt'


def history(width,noise):
    source = SOURCE/f'{width}_{noise}'/'branch.pt'
    branch = torch.load(source,map_location='cpu',weights_only=True)
    reference = None
    logs = []
    for arm in ('abrupt',*ARMS,'archive'):
        csv,path = files(width,noise,arm)
        state = torch.load(path,map_location='cpu',weights_only=True)
        assert (state['width'],state['noise'],state['steps'])==(width,noise,STEPS)
        assert state['factor']==FACTOR and state['runs']==RUNS
        assert state['digest']==branch['digest']
        if arm!='archive':
            assert state['branch']==sha256(source.read_bytes()).hexdigest()
            assert state['arm']==arm
        d = pd.read_csv(csv)
        assert d.width.eq(width).all() and d.noise.eq(noise).all()
        assert set(d.run)==set(RUNS) and not d.duplicated(['steps','run']).any()
        expected = {SWITCH+n for n in (0,1,2,3,10,30,100,300,1000,20000)}
        expected.update(range(SWITCH+1001,STEPS,1000))
        if arm!='archive':
            expected.update((85000,90000))
        assert all(set(g.steps)==expected for _,g in d.groupby('run'))
        actual = d[d.steps==SWITCH].sort_values('run')[['validation','discrete_validation']]
        if reference is None:
            reference = actual
        pd.testing.assert_frame_equal(reference,actual,check_exact=True)
        rates = [rate('original',n)*(FACTOR if n>SWITCH else 1.) for n in d.steps]
        np.testing.assert_allclose(d.lr,rates,rtol=1e-6)
        alpha = np.r_[0.,schedule('abrupt' if arm=='archive' else arm)][d.steps-SWITCH]
        if arm!='archive':
            np.testing.assert_allclose(d.alpha,alpha,atol=1e-7)
        logs.append(d.assign(arm=arm,alpha=alpha))
    return pd.concat(logs,ignore_index=True)


@torch.no_grad()
def score(width,noise,logs):
    x = load('PreNoise_6a_joint_angles',noise)
    y = load('Noised_6a_effector_locations',noise)
    truth = load('True_6a_effector_locations',noise)[15000:]
    rows = []
    for arm in ('abrupt',*ARMS,'archive'):
        _,path = files(width,noise,arm)
        ref = logs[(logs.steps==STEPS)&(logs.arm==arm)].set_index('run')
        for run in RUNS:
            ids = np.random.RandomState(run).permutation(15000)[12000:]
            inputs = torch.cat((x[ids],x[15000:]))
            net = restore(path,run)
            for discrete in (False,True):
                pred = net.forward(inputs,discrete=discrete,input_sigmoid=False)[-1]
                err = pred[3000:]-truth
                gpu = ref.loc[run,'discrete_validation' if discrete else 'validation']
                rows.append(dict(width=width,noise=noise,run=run,arm=arm,steps=STEPS,
                    discrete=discrete,validation=net.lossfn(pred[:3000],y[ids]).item(),
                    gpu_validation=gpu,test_mse=err.square().mean().item(),
                    p95_distance=err.norm(dim=1).quantile(.95).item()))
    return pd.DataFrame(rows)


if __name__=='__main__':
    torch.set_num_threads(3)
    groups = [(w,k) for w in WIDTHS for k in LEVELS]
    logs = {key:history(*key) for key in groups}
    pd.concat(logs.values()).to_csv(ROOT/'history.csv',index=False)
    scores = []
    for w,k in groups:
        scores.append(score(w,k,logs[w,k]))
        print('Scored',w,k,flush=True)
    data = pd.concat(scores,ignore_index=True)
    assert len(data)==192 and np.isfinite(data.test_mse).all()
    relative = (data.gpu_validation/data.validation-1).abs()
    print('Maximum relative difference',relative.groupby(data.discrete).max())
    assert relative[~data.discrete].max()<.001
    old = pd.read_csv(SOURCE/'scores.csv')
    keys = ['width','noise','run','discrete']
    a = data[data.arm=='archive'].set_index(keys).sort_index()
    b = old[old.factor==FACTOR].set_index(keys).sort_index()
    pd.testing.assert_index_equal(a.index,b.index)
    np.testing.assert_allclose(a.test_mse,b.test_mse,rtol=1e-6)
    data.to_csv(ROOT/'scores.csv',index=False)
