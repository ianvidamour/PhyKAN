"""Check matched pilot runs and plot endpoint medians and seed ranges."""
from itertools import product

import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure

from fourier_pilot import HERE, LAYOUTS, SEEDS, STEPS, design

torch.set_num_threads(1)
for seed in SEEDS:
    train, tests = design(seed)
    assert train.shape == (256, 5)
    assert all(points.shape == (1024, 5) for points in tests.values())
    for points in (train, tests['id']):
        assert ((points >= .1) & (points < .9)).all()
        assert (points[:, :2] < .5).any(dim=1).all()
    assert (tests['combination'][:, :2] >= .5).all()
    assert (tests['combination'] < .9).all()
    assert (tests['left'][:, 0] < .1).all() and (tests['right'][:, 0] >= .9).all()
    points = torch.cat([train, *tests.values()])
    assert len(points.unique(dim=0)) == len(points)

runs = pd.read_csv(HERE/'runs.csv')
keys = ['seed', 'noise_std', 'model', 'steps']
expected = set(product(SEEDS, (0., .2), LAYOUTS, STEPS))
assert len(runs) == len(expected) and set(runs[keys].itertuples(index=False, name=None)) == expected
metrics = ['label_mse', 'train', 'id', 'combination', 'left', 'right']
assert np.isfinite(runs[metrics]).all().all() and (runs[metrics] > 0).all().all()
clean = runs[runs.noise_std == 0]
assert np.allclose(clean.train, clean.label_mse)
endpoint = runs[runs.steps == STEPS[-1]]
summary = endpoint.groupby(['noise_std', 'model'])[metrics + ['noise_projection']].median()
summary.to_csv(HERE/'medians.csv')
print(summary.to_string())

fig = Figure(figsize=(10, 5.6), layout='constrained')
axes = fig.subplots(1, 2, sharey=True)
labels = ['PhyKAN 10/20', 'PhyKAN 10/10/10', 'Sigmoid', 'SiLU', 'ReLU']
colors = ['#006d67', '#65a337', '#903692', '#d47600', '#4167a6']
for ax, (noise, group) in zip(axes, endpoint.groupby('noise_std')):
    for i, (name, label, color) in enumerate(zip(LAYOUTS, labels, colors)):
        values = group[group.model == name][metrics[2:]]
        x = np.arange(4) + (i-2)*.15
        ax.vlines(x, values.min(), values.max(), color=color, alpha=.6, linewidth=2)
        ax.scatter(x, values.median(), color=color, label=label, s=30)
    ax.set_xticks(range(4), ['In domain', 'Missing\nquadrant', 'Left\nedge', 'Right\nedge'])
    ax.set_title('Clean training labels' if not noise else '20% training noise')
    ax.set_yscale('log')
    ax.grid(axis='y', alpha=.22)
    ax.spines[['right','top']].set_visible(False)
axes[0].set_ylabel('Clean test MSE')
fig.suptitle('5D additive Fourier pilot   ·   α = 4   ·   210 parameters   ·   8,000 Adam steps\nMedian and range across three paired seeds')
fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncol=5, frameon=False)
fig.savefig(HERE/'generalisation.png', dpi=155)

fig = Figure(figsize=(10, 4.3), layout='constrained')
axes = fig.subplots(1, 3)
for ax, metric, title in zip(axes, ['label_mse', 'id', 'combination'],
                             ['Noisy training labels', 'Clean in-domain test', 'Clean missing quadrant']):
    for name, label, color in zip(LAYOUTS, labels, colors):
        scores = runs[(runs.model == name) & (runs.noise_std == .2)].groupby('steps')[metric].median()
        ax.plot(scores.index, scores, 'o-', color=color, label=label, markersize=4)
    ax.set_yscale('log')
    ax.set_xticks(STEPS, ['500', '2k', '4k', '8k'])
    ax.set_xlabel('Adam steps')
    ax.set_title(title)
    ax.grid(axis='y', alpha=.22)
    ax.spines[['right','top']].set_visible(False)
axes[0].set_ylabel('Median MSE')
fig.suptitle('5D Fourier pilot with 20% training noise   ·   Three paired seeds')
fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncol=5, frameon=False)
fig.savefig(HERE/'learning.png', dpi=155)
