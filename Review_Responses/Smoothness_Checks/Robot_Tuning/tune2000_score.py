"""CPU verification, validation-only export and clean test of locked configurations."""
import json
import numpy as np
import pandas as pd
import torch

from tune2000_train import ROOT, LAYOUTS, SCREEN, CONFIRM, STEPS, original, rate
from tune2000_search import REPEAT, BASE
from tune2000.predict import predict
from evaluate import load


def restore(state,i):
    name = state['name']
    k,run = state['cases'][i]
    net = original(name,run,state['initial'],state['decay'])
    with torch.no_grad():
        for p,weights in zip(net.filter_params,state['filters'],strict=True):
            p.copy_(weights[i])
    return net


@torch.no_grad()
def verify(path):
    state = torch.load(path,weights_only=True,map_location='cpu')
    stage = path.name.split('_')[0]
    cases = dict(screen=SCREEN,confirm=CONFIRM,repeat=REPEAT)[stage]
    assert state['cases']==cases and state['steps']==STEPS
    d = pd.read_csv(path.with_suffix('.csv'))
    assert d.stage.eq(stage).all() and d.name.eq(state['name']).all()
    assert not d.duplicated(['noise','run','steps']).any()
    assert d.parameters.max()<=2000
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
        net = restore(state,i)
        for mode,col in [(False,'cpu_validation'),(True,'cpu_discrete_validation')]:
            pred = net.forward(x,input_sigmoid=False,discrete=mode)[-1]
            final.loc[i,col] = net.lossfn(pred,y).item()
    final['file'] = path.name
    final['member'] = range(len(cases))
    return final


def export(row):
    state = torch.load(ROOT/row.file,map_location='cpu',weights_only=True)
    shape,f = LAYOUTS[state['name']]
    model = dict(shape=shape,filters_per_edge=f,parameters=int(row.parameters),
        noise=float(row.noise),run=int(row.run),initial=state['initial'],decay=state['decay'],
        steps=STEPS,discrete_multiplier=.3,validation=float(row.cpu_validation),
        filters=[p[int(row.member)].clone() for p in state['filters']])
    torch.save(model,ROOT/f'model_{row.noise}.pt')


@torch.no_grad()
def test(frame):
    rows = []
    for row in frame.itertuples():
        k = row.noise
        x = load('PreNoise_6a_joint_angles',k)[15000:]
        truth = load('True_6a_effector_locations',k)[15000:]
        state = torch.load(ROOT/row.file,map_location='cpu',weights_only=True)
        net = restore(state,row.member)
        for mode in (False,True):
            pred = net.forward(x,input_sigmoid=False,discrete=mode)[-1]
            if row.selected:
                torch.testing.assert_close(pred,predict(x,k,mode))
                torch.testing.assert_close(pred[:1],predict(x[0],k,mode),atol=1e-5,rtol=1e-5)
            error = pred-truth
            rows.append(dict(model=row.model,noise=k,run=row.run,discrete=mode,
                selected=row.selected,test_mse=error.square().mean().item(),
                median_distance=error.norm(dim=1).median().item(),
                p95_distance=error.norm(dim=1).quantile(.95).item()))
    return pd.DataFrame(rows)


def main():
    torch.set_num_threads(3)
    winner = tuple(json.loads((ROOT/'selected.json').read_text()))
    frames = []
    for stage in ('screen','confirm','repeat'):
        for path in sorted(ROOT.glob(f'{stage}_*.pt')):
            frames.append(verify(path))
            print('Verified',path.name,flush=True)
    data = pd.concat(frames,ignore_index=True)
    for field in ('validation','discrete_validation'):
        rel = abs(data[field]/data['cpu_'+field]-1)
        print('Maximum relative discrepancy',field,rel.max(),flush=True)
        if field=='validation':
            assert rel.max()<.001
    data.to_csv(ROOT/'validation.csv',index=False)
    confirm = data[data.stage=='confirm']
    rank = np.log(confirm.cpu_validation).groupby([confirm.name,confirm.initial,confirm.decay]).mean()
    assert rank.idxmin()==winner
    repeat = data[data.stage=='repeat'].copy()
    def label(row):
        config = (row['name'],row.initial,row.decay)
        if config==winner:
            return 'tuned'
        if config==BASE:
            return 'reference'
        return 'default_schedule'
    repeat['model'] = repeat.apply(label,axis=1)
    assert not repeat.duplicated(['model','noise','run']).any()
    chosen = repeat[repeat.model=='tuned'].groupby('noise').cpu_validation.idxmin()
    repeat['selected'] = repeat.index.isin(chosen)
    assert len(chosen)==3
    for row in repeat.loc[chosen].itertuples():
        export(row)
    result = test(repeat)
    assert len(result)==2*len(repeat) and np.isfinite(result.test_mse).all()
    result.to_csv(ROOT/'test.csv',index=False)


if __name__=='__main__':
    main()
