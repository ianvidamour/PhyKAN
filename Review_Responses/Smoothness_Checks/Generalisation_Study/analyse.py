"""Summarise paired validation choices with uncertainty across target draws."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
KEY = ['seed','init','noise']


def load(folder):
    chunks = []
    for file in sorted((HERE/folder).glob('*.csv')):
        frame = pd.read_csv(file)
        pred = np.load(file.with_suffix('.npy')).reshape(len(frame), -1)
        assert not frame.duplicated(KEY+['steps']).any()
        assert len(frame) == np.prod(frame[KEY+['steps']].nunique())
        assert np.isfinite(pred).all()
        if 'left' in frame:
            for side in ('left','right'):
                np.testing.assert_allclose(frame[side], frame[[side+str(i) for i in range(4)]].mean(axis=1),
                                           rtol=2e-5)
        # Subtract the matched clean fit before projecting onto the noise.
        frame['projection'] = np.nan
        if 0 in frame.noise.values:
            rows = frame.reset_index().pivot(index=['seed','init','steps'], columns='noise', values='index')
            eps = {s: torch.randn(pred.shape[1], generator=torch.Generator().manual_seed(50000+int(s))).numpy()
                   for s in frame.seed.unique()}
            for level in rows.columns[1:]:
                diff = pred[rows[level]]-pred[rows[0]]
                e = level*np.stack([eps[s] for s in rows.index.get_level_values('seed')])
                frame.loc[rows[level],'projection'] = (diff*e).sum(1)/(e*e).sum(1)
        chunks.append(frame)
    data = pd.concat(chunks,ignore_index=True)
    data['family'] = np.where(data.model.str[0].str.isdigit(),'KAN','MLP')
    return data


def choose(data, by='family'):
    return data.loc[data.groupby(KEY+[by]).validation.idxmin()]


def compare(selected, region):
    p = selected.pivot(index=KEY, columns='family',values=region)
    assert not p.isna().any().any() and (p>0).all().all()
    result = []
    for noise, group in p.groupby(level='noise'):
        ratios = np.log(group.MLP/group.KAN).groupby(level='seed').mean()
        draws = np.random.default_rng(774).choice(ratios.values,(10000,len(ratios)))
        low, high = np.exp(np.quantile(draws.mean(1),[.025,.975]))
        result.append(dict(region=region, noise=noise, targets=len(ratios), wins=(ratios>0).sum(),
                           ratio=np.exp(ratios.mean()), lower=low, upper=high,
                           kan_median=group.KAN.median(), mlp_median=group.MLP.median()))
    return pd.DataFrame(result)


if __name__ == '__main__':
    import sys
    for folder in sys.argv[1:]:
        df = load(folder)
        assert set(df.model) == {'10/20','relu','sigmoid','silu'}
        assert len(df) == 4*20*3*2*6
        chosen = choose(df)
        assert len(chosen) == 240
        regions = [c for c in df if c.startswith(('iid','left','right','missing','gap'))]
        out = pd.concat([compare(chosen, r) for r in regions])
        print(folder, out.round(5).to_string(index=False))
        print(chosen.groupby(['noise','model']).size())
        print(df[df.steps==8000].groupby(['noise','model'])[['label','train','iid','projection']].median())
        out.to_csv(HERE/(folder+'_summary.csv'),index=False)
        chosen.to_csv(HERE/(folder+'_selected.csv'),index=False)
