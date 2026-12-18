"""Reproduce the walkthrough width and interaction sweeps with each input treatment."""
from itertools import product

import pandas as pd
import torch

if __package__:
    from .run import HERE, VARIANTS, fit
else:
    from run import HERE, VARIANTS, fit
from Interaction_Study.experiment import GRID, WIDTHS, samples

TARGETS = ('add', '0.25:0', '0.25:2')
PAIR = ('10/20', '2:5/10')


def sweep(folder, names, kinds, dim=5, seeds=range(300,308), levels=(0.,)):
    dest = HERE/folder
    dest.mkdir(exist_ok=True)
    jobs = list(product(seeds, kinds, range(1), levels))
    data = samples(seeds, kinds, dim, 256)
    print(folder, len(jobs), flush=True)
    for name in names:
        stem = name.replace('/', '_').replace(':', '-')
        archive = HERE.parent/'Interaction_Study'/folder/(stem+'_1_0.csv')
        baseline = pd.read_csv(archive)
        for variant in VARIANTS:
            path = dest/f'{stem}_{variant}.csv'
            if path.exists():
                continue
            frame = fit(data, variant, name, dim, jobs)
            frame['variant'], frame['model'] = variant, name
            keys = ['seed','kind','init','noise','model','parameters','steps']
            assert frame[keys].equals(baseline[keys])
            frame.to_csv(path.with_suffix('.tmp'), index=False)
            if variant == 'original':
                metrics = ['label','train','validation','iid','missing']
                saved = pd.read_csv(path.with_suffix('.tmp'))
                pd.testing.assert_frame_equal(saved[metrics], baseline[metrics], check_exact=True)
            path.with_suffix('.tmp').replace(path)


if __name__ == '__main__':
    torch.set_num_threads(1)
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        sweep('confirm', PAIR, TARGETS, seeds=range(400,420), levels=(0.,.2))
        sweep('width', WIDTHS, GRID)
        sweep('dim2', ('18/34','2:9/17')+PAIR, TARGETS[:2], dim=2)
        sweep('dim8', ('6/22','2:3/11')+PAIR, TARGETS[:2], dim=8)
        sweep('double', ('20/40','2:10/20','4:5/10','5:4/8'), TARGETS)
