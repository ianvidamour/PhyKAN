"""Paired Fourier results and validation choices, grouped by independent target."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KEY = ['width','kind','noise','seed']


def compare(exploratory=False):
    data = pd.concat([pd.read_csv(HERE/f'gamma_{w}.csv') for w in (2,4)],ignore_index=True)
    if exploratory:
        extra = [pd.read_csv(HERE/f'smaller_{w}.csv') for w in (2,4)]
        data = pd.concat([data,*extra],ignore_index=True)
    n = 6 if exploratory else 4
    assert len(data)==144*n*6 and not data.duplicated(KEY+['gamma','steps']).any()
    assert np.isfinite(data.drop(columns='kind')).all().all()
    assert data.groupby(KEY+['gamma']).size().eq(6).all()
    assert data.groupby(KEY).gamma.nunique().eq(n).all()
    fixed = data.loc[data.groupby(KEY+['gamma']).validation.idxmin()].copy()
    fixed['choice'] = fixed.gamma.map(lambda g: 'raw' if g==0 else f'{g:.3f}')
    # Sorting favours bypass and smaller gamma on exact validation ties.
    order = fixed.sort_values(['gamma','steps'])
    selected = order.loc[order.groupby(KEY).validation.idxmin()].assign(choice='tuned')
    scores = pd.concat([fixed,selected],ignore_index=True)
    rows = []
    for (width,kind,noise),group in scores.groupby(KEY[:3]):
        err = group.pivot(index='seed',columns='choice',values='missing')
        assert err.index.tolist()==list(range(600,612)) and (err>0).all().all()
        for reference in ('raw','0.197'):
            for candidate in err:
                if reference==candidate:
                    continue
                log = np.log(err[reference]/err[candidate]).to_numpy()
                sample = np.random.default_rng(557).choice(log,(20000,len(log)))
                low,high = np.exp(np.quantile(sample.mean(1),[.025,.975]))
                rows.append(dict(width=width,kind=kind,noise=noise,reference=reference,
                                 candidate=candidate,ratio=np.exp(log.mean()),lower=low,upper=high,
                                 wins=(log>0).sum(),median_mse=err[candidate].median()))
    return scores,pd.DataFrame(rows)


if __name__=='__main__':
    scores,results = compare()
    scores.to_csv(HERE/'gamma_selected.csv',index=False)
    results.to_csv(HERE/'gamma_effects.csv',index=False)

    scores,results = compare(exploratory=True)
    scores.to_csv(HERE/'extended_selected.csv',index=False)
    results.to_csv(HERE/'extended_effects.csv',index=False)
