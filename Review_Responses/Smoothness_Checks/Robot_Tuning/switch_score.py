"""Lock the validation decision before scoring any of the clean robot targets."""
import numpy as np
import pandas as pd
import torch

from switch_train import ROOT, WIDTHS, LEVELS, RUNS, FACTORS, SWITCH, STEPS, rate
from evaluate import load, restore


def history(width, noise):
    folder = ROOT/f'{width}_{noise}'
    base = pd.read_csv(folder/'branch.csv')
    reference = base[base.steps==SWITCH].sort_values('run')
    assert reference.run.tolist()==RUNS
    np.testing.assert_allclose(base.lr,[rate('original',n) for n in base.steps],rtol=1e-6)
    common = torch.load(folder/'branch.pt',map_location='cpu',weights_only=True)
    assert all(v['step'].item()==SWITCH for v in common['adam']['state'].values())
    logs = []
    for factor in FACTORS:
        d = pd.read_csv(folder/f'{factor}.csv')
        assert d.width.eq(width).all() and d.noise.eq(noise).all()
        assert not d.duplicated(['steps','run']).any() and set(d.run)==set(RUNS)
        expected = {SWITCH+n for n in (0,1,2,3,10,30,100,300,1000,20000)}
        expected.update(range(SWITCH+1001,STEPS,1000))
        assert all(set(g.steps)==expected for _,g in d.groupby('run'))
        for col in ('validation','discrete_validation'):
            np.testing.assert_array_equal(d[d.steps==SWITCH].sort_values('run')[col],reference[col])
        rates = [rate('original',n)*(factor if n>SWITCH else 1.) for n in d.steps]
        np.testing.assert_allclose(d.lr,rates,rtol=1e-6)
        state = torch.load(folder/f'{factor}.pt',map_location='cpu',weights_only=True)
        for key in ('width','noise','runs','digest'):
            assert state[key]==common[key]
        assert state['factor']==factor and state['steps']==STEPS
        logs.append(d.assign(factor=factor))
    return pd.concat(logs,ignore_index=True)


@torch.no_grad()
def score(width, noise, logs):
    folder = ROOT/f'{width}_{noise}'
    x = load('PreNoise_6a_joint_angles',noise)
    y = load('Noised_6a_effector_locations',noise)
    truth = load('True_6a_effector_locations',noise)[15000:]
    rows = []
    for factor in (0.,*FACTORS):
        path = folder/(f'{factor}.pt' if factor else 'branch.pt')
        stop = STEPS if factor else SWITCH
        ref = logs[(logs.steps==stop)&(logs.factor==(factor or 1.))].set_index('run')
        for run in RUNS:
            ids = np.random.RandomState(run).permutation(15000)[12000:]
            inputs = torch.cat((x[ids],x[15000:]))
            net = restore(path,run)
            for discrete in (False,True):
                pred = net.forward(inputs,discrete=discrete,input_sigmoid=False)[-1]
                err = pred[3000:]-truth
                gpu = ref.loc[run,'discrete_validation' if discrete else 'validation']
                rows.append(dict(width=width,noise=noise,run=run,factor=factor,steps=stop,
                    discrete=discrete,validation=net.lossfn(pred[:3000],y[ids]).item(),
                    gpu_validation=gpu,test_mse=err.square().mean().item(),
                    p95_distance=err.norm(dim=1).quantile(.95).item()))
    return pd.DataFrame(rows)


def main():
    torch.set_num_threads(3)
    groups = [(w,k) for w in WIDTHS for k in LEVELS]
    logs = {key:history(*key) for key in groups}
    data = pd.concat(logs.values(),ignore_index=True)
    data.to_csv(ROOT/'history.csv',index=False)
    final = data[data.steps==STEPS]
    assert len(final)==96
    ranking = np.exp(np.log(final.validation).groupby(final.factor).mean())
    choice = ranking.idxmin()
    ranking.rename('validation').to_csv(ROOT/'selection.csv')
    print('Selected',choice,ranking.to_dict(),flush=True)
    rows = []
    for w,k in groups:
        rows.append(score(w,k,logs[w,k]))
        print('Scored',w,k,flush=True)
    results = pd.concat(rows,ignore_index=True)
    assert len(results)==240 and np.isfinite(results.test_mse).all()
    relative = (results.gpu_validation/results.validation-1).abs()
    print('Maximum relative validation discrepancy',relative.groupby(results.discrete).max())
    check = results[(results.steps==STEPS)&~results.discrete]
    assert np.log(check.validation).groupby(check.factor).mean().idxmin()==choice
    assert relative[~results.discrete].max()<.001
    results.to_csv(ROOT/'scores.csv',index=False)


if __name__=='__main__':
    main()
