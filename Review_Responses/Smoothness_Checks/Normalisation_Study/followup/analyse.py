"""Paired seed-level analysis for the pre-specified normalisation grid."""
from itertools import combinations, product

import numpy as np
import pandas as pd

if __package__:
    from .train import HERE, JOBS, KINDS, LAYOUTS, NOISE, SEEDS, STEPS, runs
else:
    from train import HERE, JOBS, KINDS, LAYOUTS, NOISE, SEEDS, STEPS, runs

CELL = ['model', 'kind', 'noise']
CASE = CELL + ['seed', 'init']
PRIMARY = ('4:5/10', '0.25:0', 0.)


def read():
    frames = []
    keys = ['seed','kind','init','noise','steps']
    grid = pd.MultiIndex.from_tuples([(*job, step) for job in JOBS for step in STEPS],
                                     names=keys).sort_values()
    for model, variant, path in runs():
        df = pd.read_csv(path)
        assert df.model.eq(model).all() and df.variant.eq(variant).all()
        assert df.parameters.eq(LAYOUTS[model]).all()
        pd.testing.assert_index_equal(df.set_index(keys).index.sort_values(), grid)
        assert np.isfinite(df.select_dtypes('number')).all().all()
        assert (df[['validation','iid','missing']] > 0).all().all()
        if variant != 'original':
            assert df.outside_train.max() <= .05
        assert (df.loc[df.noise == 0,'label'] == df.loc[df.noise == 0,'train']).all()
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def choose(raw):
    """First minimum in step order for each treatment, then compare validation only."""
    ordered = raw.sort_values('steps', kind='stable').reset_index(drop=True)
    best = ordered.loc[ordered.groupby(CASE+['variant']).validation.idxmin()].copy()
    scores = best.pivot(index=CASE, columns='variant', values='validation')
    use_hidden = scores.hidden < scores.original
    rule = best[best.variant != 'input_and_hidden'].copy()
    rule = rule[rule.variant.eq('hidden') == use_hidden.reindex(rule.set_index(CASE).index).values]
    rule['choice'] = rule.variant
    rule['variant'] = 'validation_rule'
    assert len(rule) == len(scores)
    return pd.concat([best, rule], ignore_index=True)


def bootstrap(logs, simultaneous=False):
    """Rows are contrasts, columns are the same 20 seeds for every contrast."""
    x = logs.loc[:,list(SEEDS)].to_numpy()
    assert np.isfinite(x).all()
    n = x.shape[1]
    draws = np.random.default_rng(557).integers(n, size=(20000,n))
    weights = np.stack([(draws == i).mean(1) for i in range(n)], axis=1)
    means = x.mean(1)
    sampled = weights @ x.T
    lower, upper = np.quantile(sampled, [.025,.975], axis=0)
    result = pd.DataFrame(dict(ratio=np.exp(means), lower=np.exp(lower), upper=np.exp(upper),
                               wins=(x>0).sum(1)), index=logs.index)
    if simultaneous:
        se = x.std(1, ddof=1)/np.sqrt(n)
        assert (se > 0).all()
        max_error = np.max(np.abs(sampled-means)/se, axis=1)
        critical = np.quantile(max_error, .95)
        result['band_low'] = np.exp(means-critical*se)
        result['band_high'] = np.exp(means+critical*se)
        result['evidence'] = np.select([result.band_low>1, result.band_high<1],
                                       ['helps','hurts'], default='uncertain')
    return result


def contrast(selected, candidate='hidden', region='missing', simultaneous=False):
    values = selected.pivot(index=CASE, columns='variant', values=region)
    if candidate == 'input_and_hidden':
        values = values.loc[values.index.get_level_values('model') == '4:5/10']
    logs = np.log(values.original/values[candidate]).droplevel('init').unstack('seed')
    result = bootstrap(logs, simultaneous)
    result['median_original'] = values.original.groupby(level=CELL).median()
    result['median_candidate'] = values[candidate].groupby(level=CELL).median()
    return result, logs


def architecture_effects(logs):
    """Ratios of normalisation gains on the same clean first-pair targets."""
    primary = logs.xs(PRIMARY[1:], level=['kind','noise'])
    changes = {f'{a} vs {b}': primary.loc[a]-primary.loc[b]
               for a,b in combinations(LAYOUTS, 2)}
    return bootstrap(pd.DataFrame(changes).T.rename_axis('gain_contrast'))


def deployment(selected):
    values = selected.pivot(index=CASE, columns='variant', values='missing')
    rows = []
    for reference in ('original','hidden'):
        logs = np.log(values[reference]/values.validation_rule)
        by_seed = logs.groupby(level=['model','seed']).mean().unstack()
        scores = bootstrap(by_seed)
        scores['reference'] = reference
        rows.append(scores)
    rule = selected[selected.variant == 'validation_rule']
    frequency = rule.choice.eq('hidden').groupby(rule.model).mean()
    result = pd.concat(rows)
    result['fraction_hidden'] = result.index.map(frequency)
    return result.reset_index()


def analyse(raw):
    selected = choose(raw)
    grid, logs = contrast(selected, simultaneous=True)
    assert set(grid.index) == set(product(LAYOUTS, KINDS, NOISE))
    grid['iid_ratio'] = contrast(selected, region='iid')[0].ratio
    grid['final_ratio'] = contrast(raw[raw.steps == STEPS[-1]])[0].ratio
    grid['validation_rule_ratio'] = contrast(selected, 'validation_rule')[0].ratio
    supplied = contrast(selected, 'input_and_hidden')[0]
    return selected, grid, supplied, architecture_effects(logs), deployment(selected)


if __name__ == '__main__':
    selected, grid, supplied, architecture, policy = analyse(read())
    selected.to_csv(HERE/'selected.csv', index=False)
    grid.to_csv(HERE/'effects.csv')
    supplied.to_csv(HERE/'supplied.csv')
    architecture.to_csv(HERE/'architecture.csv')
    policy.to_csv(HERE/'validation_rule.csv', index=False)
