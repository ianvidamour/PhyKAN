"""Within-run validation selection and paired target-level comparisons."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PAIR = ['seed','kind','init','noise']
KEY = PAIR + ['variant']


def read(folder):
    rows = []
    for path in sorted((HERE/folder).glob('*.csv')):
        df = pd.read_csv(path, dtype={'scale':str})
        assert not df.duplicated(PAIR+['steps']).any()
        assert set(df.steps)=={500,1000,2000,4000,6000,8000}
        assert df.groupby(PAIR).size().eq(6).all()
        assert np.isfinite(df[['validation','iid','missing','label','train']]).all().all()
        assert np.allclose(df.loc[df.noise==0,'train'],df.loc[df.noise==0,'label'])
        variant = df.model.iat[0]
        if df.cap.iat[0]:
            variant += ' cap'
        elif df.scale.iat[0]!='1':
            variant += ' x'+df.scale.iat[0]
        df['variant'] = variant
        rows.append(df)
    return pd.concat(rows,ignore_index=True)


def select(df):
    # A single MLP comparator selected jointly over activation and checkpoint.
    df = df.copy()
    df.loc[~df.model.str.contains('/'),'variant'] = 'MLP'
    return df.loc[df.groupby(KEY).validation.idxmin()].copy()


def paired(df, baseline, candidate, metric):
    p = df[df.variant.isin([baseline,candidate])].pivot(index=PAIR, columns='variant', values=metric)
    assert p.notna().all().all() and (p>0).all().all()
    logs = np.log(p[baseline]/p[candidate]).groupby(level=['kind','noise','seed']).mean()
    rows = []
    for (kind, noise), s in logs.groupby(level=['kind','noise']):
        sampled = np.random.default_rng(557).choice(s.values,(10000,len(s)))
        lo, hi = np.exp(np.quantile(sampled.mean(1),[.025,.975]))
        rows.append(dict(kind=kind,noise=noise,metric=metric,baseline=baseline,candidate=candidate,
                         ratio=np.exp(s.mean()),lo=lo,hi=hi,wins=(s>0).sum(),targets=len(s)))
    return pd.DataFrame(rows)


def summary(folder):
    df = read(folder)
    chosen = select(df)
    by = ['kind','noise','variant']
    columns = ['train','iid','missing','steps','saturation','gain','cutoff','slope']
    table = chosen.groupby(by)[columns].median()
    table['final_sat'] = df[df.steps==8000].groupby(by).saturation.median()
    table.to_csv(HERE/(folder+'_summary.csv'))
    return table


if __name__ == '__main__':
    import sys
    for folder in sys.argv[1:]:
        print(summary(folder).round(5).to_string())
