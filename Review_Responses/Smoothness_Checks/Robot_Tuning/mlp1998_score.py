"""Check saved MLPs on CPU, export by validation, compare paired clean pose errors."""
import json
import numpy as np
import pandas as pd
import torch

from mlp1998_train import ROOT, LAYOUTS, DEFAULT, SCREEN, CONFIRM, REPEAT, BASE, STEPS, rate
from mlp1998.predict import build, predict
from evaluate import load
from tune2000_score import restore as phykan_restore


def restore(state,i):
    net = build(state['shape'])
    with torch.no_grad():
        for p,w in zip(net.parameters(),state['params'],strict=True):
            p.copy_(w[i])
    return net.eval()


@torch.no_grad()
def verify(path):
    state = torch.load(path,weights_only=True,map_location='cpu')
    stage = path.name.split('_')[0]
    cases = dict(screen=SCREEN,confirm=CONFIRM,repeat=REPEAT)[stage]
    assert state['cases']==cases and state['steps']==STEPS and state['shape']==LAYOUTS[state['name']]
    d = pd.read_csv(path.with_suffix('.csv'))
    assert d.stage.eq(stage).all() and d.name.eq(state['name']).all()
    assert d.initial.eq(state['initial']).all() and d.decay.eq(state['decay']).all()
    assert not d.duplicated(['noise','run','steps']).any()
    assert d.parameters.eq(1998).all()
    expected = set(range(1,STEPS,1000)) | {80000,STEPS}
    assert len(d)==len(cases)*len(expected)
    assert all(set(g.steps)==expected for _,g in d.groupby(['noise','run']))
    np.testing.assert_allclose(d.lr,[rate(n,state['initial'],state['decay']) for n in d.steps],rtol=1e-6)
    final = d[d.steps==STEPS].copy().reset_index(drop=True)
    assert list(zip(final.noise,final.run))==cases
    for i,(k,r) in enumerate(cases):
        ids = np.random.RandomState(r).permutation(15000)[12000:]
        x = load('PreNoise_6a_joint_angles',k)[ids]
        y = load('Noised_6a_effector_locations',k)[ids]
        final.loc[i,'cpu_validation'] = (restore(state,i)(x)-y).square().mean().item()
    final['file'] = path.name
    final['member'] = range(len(cases))
    return final


def export(row):
    state = torch.load(ROOT/row.file,map_location='cpu',weights_only=True)
    net = restore(state,row.member)
    model = dict(shape=state['shape'],parameters=1998,noise=float(row.noise),run=int(row.run),
                 initial=state['initial'],decay=state['decay'],steps=STEPS,
                 validation=float(row.cpu_validation),state_dict=net.state_dict())
    torch.save(model,ROOT/f'model_{row.noise}.pt')


def metrics(model,k,run,pred,truth,selected):
    err = pred-truth
    distance = err.norm(dim=1)
    return dict(model=model,noise=k,run=run,selected=selected,
                test_mse=err.square().mean().item(),median_distance=distance.median().item(),
                p95_distance=distance.quantile(.95).item())


@torch.no_grad()
def test(frame):
    rows = []
    for row in frame.itertuples():
        k = row.noise
        x = load('PreNoise_6a_joint_angles',k)[15000:]
        truth = load('True_6a_effector_locations',k)[15000:]
        state = torch.load(ROOT/row.file,map_location='cpu',weights_only=True)
        pred = restore(state,row.member)(x)
        if row.selected:
            torch.testing.assert_close(pred,predict(x,k))
            torch.testing.assert_close(pred[:1],predict(x[0],k),atol=1e-5,rtol=1e-5)
        rows.append(metrics(row.model,k,row.run,pred,truth,row.selected))
    source = ROOT.parent/'tune2000'
    phy = torch.load(source/'repeat_wide_0.02_0.99.pt',weights_only=True,map_location='cpu')
    assert phy['cases']==REPEAT and phy['steps']==STEPS
    old = pd.read_csv(source/'test.csv')
    old = old[(old.model=='tuned')&~old.discrete].set_index(['noise','run'])
    for i,(k,r) in enumerate(REPEAT):
        net = phykan_restore(phy,i)
        assert sum(p.numel() for p in net.filter_params)==1998
        x = load('PreNoise_6a_joint_angles',k)[15000:]
        truth = load('True_6a_effector_locations',k)[15000:]
        pred = net.forward(x,input_sigmoid=False,discrete=False)[-1]
        ref = old.loc[(k,r)]
        record = metrics('phykan',k,r,pred,truth,bool(ref.selected))
        for field in ('test_mse','median_distance','p95_distance'):
            np.testing.assert_allclose(record[field],ref[field],rtol=1e-6)
        rows.append(record)
    return pd.DataFrame(rows)


def main():
    torch.set_num_threads(3)
    winner = tuple(json.loads((ROOT/'selected.json').read_text()))
    data = pd.concat([verify(path) for stage in ('screen','confirm','repeat')
                      for path in sorted(ROOT.glob(f'{stage}_*.pt'))],ignore_index=True)
    print('Verified',len(data),'fits. Maximum relative validation discrepancy',
          abs(data.validation/data.cpu_validation-1).max())
    np.testing.assert_allclose(data.validation,data.cpu_validation,rtol=.001)
    data.to_csv(ROOT/'validation.csv',index=False)
    confirm = data[data.stage=='confirm']
    rank = np.log(confirm.cpu_validation).groupby([confirm.name,confirm.initial,confirm.decay]).mean()
    assert rank.idxmin()==winner
    repeat = data[data.stage=='repeat'].copy()
    def label(row):
        config = (row['name'],row.initial,row.decay)
        if config==winner:
            return 'mlp'
        if config==BASE:
            return 'reference'
        if config==(winner[0],.001,.99):
            return 'decay_control'
        assert config==(winner[0],*DEFAULT)
        return 'default_schedule'
    repeat['model'] = repeat.apply(label,axis=1)
    assert not repeat.duplicated(['model','noise','run']).any()
    chosen = repeat[repeat.model=='mlp'].groupby('noise').cpu_validation.idxmin()
    repeat['selected'] = repeat.index.isin(chosen)
    assert len(chosen)==3
    for row in repeat.loc[chosen].itertuples():
        export(row)
    result = test(repeat)
    assert len(result)==len(repeat)+12 and np.isfinite(result.test_mse).all()
    result.to_csv(ROOT/'test.csv',index=False)


if __name__=='__main__':
    main()
