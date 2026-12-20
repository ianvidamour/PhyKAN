"""Verify model selection, export an individual model per dataset and score clean targets."""
import json
import sys
import torch
import numpy as np
import pandas as pd
from scaling_train import ROOT, LAYOUTS, DEFAULT, SCREEN, CONFIRM, REPEAT, STEPS, spec, rate
from scaling.predict import predict, restore
from evaluate import load


def snapshot(state,index):
    k,r = state['cases'][index]
    small = {key:v for key,v in state.items() if key not in ('weights','cases')}
    small.update(noise=k,run=r,weights=[w[index].clone() for w in state['weights']])
    return small


def forward(net,x,family,discrete=False):
    if family=='mlp':
        return net(x)
    return torch.cat([net.forward(chunk,discrete=discrete,input_sigmoid=False)[-1]
                      for chunk in x.split(500)])


@torch.no_grad()
def verify(path,budget,family):
    state = torch.load(path,weights_only=True,map_location='cpu')
    stage = path.name.split('_')[0]
    cases = dict(screen=SCREEN,confirm=CONFIRM,repeat=REPEAT)[stage]
    assert state['cases']==cases and state['steps']==STEPS
    for key,val in spec(budget,family,state['layout']).items():
        assert state[key]==val
    d = pd.read_csv(path.with_suffix('.csv'))
    assert d.stage.eq(stage).all() and d.parameters.eq(state['count']).all()
    for key in ('layout','initial','decay'):
        assert d[key].eq(state[key]).all()
    assert not d.duplicated(['noise','run','steps']).any()
    expected = set(range(1,STEPS,1000)) | {80000,STEPS}
    assert len(d)==len(cases)*len(expected)
    assert all(set(g.steps)==expected for _,g in d.groupby(['noise','run']))
    np.testing.assert_allclose(d.lr,[rate(n,family,state['initial'],state['decay']) for n in d.steps],rtol=1e-6)
    final = d[d.steps==STEPS].copy().reset_index(drop=True)
    assert list(zip(final.noise,final.run))==cases
    for i,(k,r) in enumerate(cases):
        ids = np.random.RandomState(r).permutation(15000)[12000:]
        x = load('PreNoise_6a_joint_angles',k)[ids]
        y = load('Noised_6a_effector_locations',k)[ids]
        net = restore(snapshot(state,i))
        final.loc[i,'cpu_validation'] = (forward(net,x,family)-y).square().mean().item()
    final['file'] = path.name
    final['member'] = range(len(cases))
    return final


def select(budget,family):
    folder = ROOT/f'{budget}_{family}'
    winner = tuple(json.loads((folder/'selected.json').read_text()))
    frames = []
    for stage in ('screen','confirm','repeat'):
        for path in sorted(folder.glob(f'{stage}_*.pt')):
            frames.append(verify(path,budget,family))
    data = pd.concat(frames,ignore_index=True)
    assert data.groupby('stage').size().to_dict()==dict(screen=39,confirm=27,repeat=36)
    rel = abs(data.validation/data.cpu_validation-1)
    print(budget,family,'verified',len(data),'largest relative MSE difference',rel.max(),flush=True)
    np.testing.assert_allclose(data.validation,data.cpu_validation,rtol=.001)
    data.to_csv(folder/'validation.csv',index=False)
    confirm = data[data.stage=='confirm']
    rank = np.log(confirm.cpu_validation).groupby([confirm.layout,confirm.initial,confirm.decay]).mean()
    assert rank.idxmin()==winner
    repeat = data[data.stage=='repeat'].copy()
    repeat['winner'] = [(r.layout,r.initial,r.decay)==winner for r in repeat.itertuples()]
    assert repeat.winner.sum()==12
    chosen = repeat[repeat.winner].groupby('noise').cpu_validation.idxmin()
    repeat['selected'] = repeat.index.isin(chosen)
    assert len(chosen)==3
    for row in repeat.loc[chosen].itertuples():
        state = torch.load(folder/row.file,map_location='cpu',weights_only=True)
        small = snapshot(state,row.member)
        small['validation'] = row.cpu_validation
        torch.save(small,folder/f'model_{row.noise}.pt')
    return repeat


@torch.no_grad()
def score(budget,family,repeat):
    folder = ROOT/f'{budget}_{family}'
    rows = []
    for row in repeat.itertuples():
        k = row.noise
        x = load('PreNoise_6a_joint_angles',k)[15000:]
        y = load('True_6a_effector_locations',k)[15000:]
        state = torch.load(folder/row.file,map_location='cpu',weights_only=True)
        net = restore(snapshot(state,row.member))
        for mode in ([False,True] if family=='phykan' else [False]):
            out = forward(net,x,family,mode)
            if row.selected and not mode:
                torch.testing.assert_close(out[:16],predict(x[:16],budget,family,k),atol=2e-5,rtol=1e-5)
                torch.testing.assert_close(out[:1],predict(x[0],budget,family,k),atol=2e-5,rtol=1e-5)
            err = out-y
            distance = err.norm(dim=1)
            rows.append(dict(budget=budget,family=family,count=state['count'],layout=row.layout,
                initial=row.initial,decay=row.decay,noise=k,run=row.run,winner=row.winner,
                selected=row.selected,discrete=mode,test_mse=err.square().mean().item(),
                median_distance=distance.median().item(),p95_distance=distance.quantile(.95).item()))
    result = pd.DataFrame(rows)
    assert np.isfinite(result.test_mse).all()
    result.to_csv(folder/'test.csv',index=False)
    return result


def main(budget):
    repeats = {f:select(budget,f) for f in DEFAULT}
    data = pd.concat([score(budget,f,repeats[f]) for f in DEFAULT],ignore_index=True)
    data.to_csv(ROOT/f'comparison_{budget}.csv',index=False)
    m = data[data.winner & ~data.discrete].pivot(index=['noise','run'],columns='family',values='test_mse')
    assert m.shape==(12,2) and m.notna().all().all()
    print(budget,np.exp(np.log(m).mean()).to_dict(),(m.phykan<m.mlp).sum(),flush=True)


if __name__=='__main__':
    torch.set_num_threads(3)
    for budget in LAYOUTS:
        if len(sys.argv)==1 or str(budget) in sys.argv[1:]:
            main(budget)
