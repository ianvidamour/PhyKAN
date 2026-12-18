"""Data loading, paired comparisons and plotting for the PhyKAN walkthrough."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
GENERAL = 'Generalisation_Study'
INTERACTION = 'Interaction_Study'
FILES = set()
TEAL, ORANGE, BLUE, PURPLE, INK = '#00776b', '#b64819', '#375ba6', '#854997', '#20374e'


def style():
    """Use redundant line styles and a light background for printed copies."""
    plt.rcParams.update({'figure.dpi': 112, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
                         'axes.spines.right': False, 'axes.spines.top': False, 'axes.axisbelow': True,
                         'axes.titleweight': 'bold', 'axes.titlecolor': INK, 'axes.titlepad': 10,
                         'axes.titlesize': 11, 'axes.labelsize': 10, 'font.size': 10,
                         'legend.fontsize': 9, 'legend.frameon': False, 'axes.grid': True,
                         'grid.alpha': .18, 'axes.grid.axis': 'y', 'lines.linewidth': 2})


def table(path, **kwargs):
    """Resolve data relative to this module so the extracted folder is portable."""
    path = ROOT / path
    FILES.add(path.relative_to(ROOT))
    return pd.read_csv(path, **kwargs)


def historical(name):
    paths = list((ROOT/'results').rglob('Fourier_'+name+'_results/runs.csv'))
    if len(paths) != 1:
        raise ValueError(f'Expected one file for {name}, found {len(paths)}')
    return table(paths[0])


def one_dimension():
    data = []
    base = ROOT/'results/Training_Budget_Studies/Shared/1D'
    for path in sorted(base.glob('Fourier_1D_adam_30k*results/*/runs.csv')):
        df = table(path).rename(columns={'filters': 'width'})
        data.append(df.assign(parameters=3*df.width, model=path.parent.name))
    return pd.concat(data, ignore_index=True)


def runs(study, folder):
    """Read checkpoints and label each fixed model or scale intervention."""
    entries = []
    for path in sorted((ROOT/study/folder).glob('*.csv')):
        df = table(path, dtype={'scale': str})
        df['variant'] = df.model
        if study == INTERACTION:
            if df.cap.iloc[0]:
                df['variant'] += ' cap'
            elif df.scale.iloc[0] != '1':
                df['variant'] += ' x'+df.scale.iloc[0]
        else:
            df['kind'] = 'add'
        entries.append(df)
    data = pd.concat(entries, ignore_index=True)
    keys = ['seed', 'init', 'noise', 'kind', 'variant']
    if data.duplicated(keys+['steps']).any() or not data.groupby(keys).size().eq(6).all():
        raise ValueError(f'Incomplete or duplicate runs in {folder}')
    if not np.isfinite(data[['validation', 'iid']]).all().all():
        raise ValueError('Non-finite losses')
    return data


def choose(data, group='variant'):
    """Use only in-support validation loss, separately for every matched case."""
    data = data.reset_index(drop=True)
    keys = ['seed','init','noise','kind',group]
    return data.loc[data.groupby(keys).validation.idxmin()].copy()


def paired(data, region, reference, candidate, rng_seed=774):
    """One condition only. Pair by target and initialisation, then bootstrap targets."""
    if len(data[['noise','kind']].drop_duplicates()) != 1:
        raise ValueError('Select one noise level and one target family')
    pair = data.pivot(index=['seed','init'], columns='variant', values=region)[[reference,candidate]]
    if not np.isfinite(pair).all().all() or (pair <= 0).any().any():
        raise ValueError('Need a positive error for each member of every pair')
    log_ratio = np.log(pair[reference]/pair[candidate]).groupby(level='seed').mean()
    samples = np.random.default_rng(rng_seed).choice(log_ratio.to_numpy(), (10000,len(log_ratio)))
    lower, upper = np.exp(np.quantile(samples.mean(axis=1), [.025,.975]))
    return dict(ratio=np.exp(log_ratio.mean()), lower=lower, upper=upper,
                wins=int((log_ratio>0).sum()), targets=len(log_ratio),
                reference_median=pair[reference].median(), candidate_median=pair[candidate].median())


def split_diagram():
    """Show the exact geometry in the first two coordinates, without simulated samples."""
    fig, axes = plt.subplots(1,3,figsize=(9,3.25),layout='constrained')
    cases = [('Unseen combination',[(.5,.5,.5,.5)]),
             ('Interior gap',[(.4,0,.2,1)]),
             ('Boundary extrapolation',[(0,0,.1,1),(.9,0,.1,1)])]
    for ax, (title, regions) in zip(axes,cases):
        ax.set_facecolor('#d8efeb')
        ax.grid(False)
        for x,y,w,h in regions:
            ax.add_patch(Rectangle((x,y), w,h, facecolor='#fae2cc', edgecolor=ORANGE, hatch='///'))
        ax.set(xlim=(0,1),ylim=(0,1),xlabel='$x_1$',ylabel='$x_2$',aspect='equal')
        ax.set_title(title)
    fig.supxlabel('Green = training support and validation     /     Hatched = excluded test region',size=10)
    plt.show()


def forest(ax, rows, title, xlabel):
    """Draw paired geometric means and percentile intervals on a log scale."""
    for offset, (noise, block) in zip([.13,-.13],rows.groupby('noise')):
        color = TEAL if noise==0 else ORANGE
        y = np.arange(len(block))[::-1]+offset
        ax.hlines(y,block.lower,block.upper,color=color,lw=2)
        ax.scatter(block.ratio,y,color=color,marker='o' if noise==0 else 's',
                   label='Clean labels' if noise==0 else '20% noise',zorder=3)
        ax.set_yticks(np.arange(len(block))[::-1], block.label)
    ax.set_xscale('log')
    ax.axvline(1,color=INK,ls='--',lw=1)
    ax.set_ylim(-1.05,len(block)-.55)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.legend(loc='lower center',ncol=2,fontsize=8)
    ax.grid(False)
