"""Validate coverage and join the locked comparisons with the 1,998-parameter study."""
import json
import numpy as np
import pandas as pd
from scaling_train import ROOT, LAYOUTS, DEFAULT, spec, REPEAT


def main():
    layouts,configs,rows = [],[],[]
    old = pd.read_csv(ROOT.parent/'mlp1998'/'test.csv')
    old = old[old.model.isin(DEFAULT)].rename(columns={'model':'family'})
    rows.append(old.assign(budget=2000,count=1998))
    for b in LAYOUTS:
        scores = pd.read_csv(ROOT/f'comparison_{b}.csv')
        for family in DEFAULT:
            folder = ROOT/f'{b}_{family}'
            index,lr,gamma = json.loads((folder/'selected.json').read_text())
            v = pd.read_csv(folder/'validation.csv')
            assert len(v)==102
            for i in range(5):
                layouts.append(dict(budget=b,layout=i,**spec(b,family,i)))
            s = spec(b,family,index)
            chosen = scores[(scores.family==family)&scores.winner&~scores.discrete]
            assert list(zip(chosen.noise,chosen.run))==REPEAT
            assert chosen.layout.eq(index).all() and chosen.initial.eq(lr).all() and chosen.decay.eq(gamma).all()
            assert chosen.selected.sum()==3
            configs.append(dict(budget=b,layout=index,**s,initial=lr,decay=gamma))
            rows.append(chosen)
    pd.DataFrame(layouts).to_csv(ROOT/'layouts.csv',index=False)
    pd.DataFrame(configs).to_csv(ROOT/'configurations.csv',index=False)
    keys = ['budget','count','noise','run','family']
    data = pd.concat(rows,ignore_index=True)[keys+['selected','test_mse','median_distance','p95_distance']]
    assert len(data)==96 and not data.duplicated(keys).any()
    data.to_csv(ROOT/'paired.csv',index=False)
    pairs = data.pivot(index=keys[:-1],columns='family',values='test_mse')
    assert pairs.notna().all().all()
    result = np.exp(np.log(pairs).groupby(level='count').mean())
    result['phykan_reduction_pct'] = 100*(1-result.phykan/result.mlp)
    result['phykan_wins'] = (pairs.phykan<pairs.mlp).groupby(level='count').sum()
    result.to_csv(ROOT/'summary.csv')
    print(result.to_string())


if __name__=='__main__':
    main()
