"""Check matched runs and compare treatments and widths after validation selection."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import phykan_walkthrough as w

TREATMENTS = ('original', 'hidden', 'input_and_hidden')
FITS = dict(confirm=240, width=336, dim2=64, dim8=64, double=96)
METRICS = ['label','train','validation','iid','missing']
KEYS = ['model','parameters','seed','init','kind','noise','steps']


def load_sweep(folder):
    """Require every model and treatment to match the archived job grid exactly."""
    archive = w.runs(w.INTERACTION, folder)
    kan = archive[archive.model.str.contains('/')].set_index(KEYS).sort_index()
    assert len(kan) == FITS[folder]*6
    raw = pd.concat([pd.read_csv(p) for p in sorted((HERE/folder).glob('*.csv'))],
                    ignore_index=True)
    assert set(raw.variant) == set(TREATMENTS)
    assert np.isfinite(raw[METRICS]).all().all()
    for treatment, data in raw.groupby('variant'):
        data = data.set_index(KEYS).sort_index()
        pd.testing.assert_index_equal(data.index, kan.index)
        if treatment == 'original':
            pd.testing.assert_frame_equal(data[METRICS], kan[METRICS], check_exact=True)
        else:
            assert data.outside_train.max() <= .05

    # Validation selects checkpoints separately for every architecture and treatment.
    raw['treatment'] = raw.variant
    raw['variant'] = raw.model+' '+raw.treatment
    dense = archive[~archive.model.str.contains('/')].assign(variant='dense', treatment='dense')
    columns = KEYS+METRICS+['variant','treatment']
    return w.choose(pd.concat([raw[columns], dense[columns]], ignore_index=True))


def comparisons(selected):
    """Pair on the same target and initialisation within each experiment."""
    rows = []
    for (folder, kind, noise), group in selected.groupby(['folder','kind','noise']):
        pairs = []
        for model in group[group.treatment!='dense'].model.unique():
            for treatment in TREATMENTS[1:]:
                pairs.append(('normalisation', model+' original', model+' '+treatment))
        if folder in ('confirm','width'):
            for treatment in TREATMENTS:
                pairs.append(('width', '10/20 '+treatment, '2:5/10 '+treatment))
                pairs.append(('dense', 'dense', '2:5/10 '+treatment))
        for contrast, reference, candidate in pairs:
            for region in ('missing','iid'):
                scores = w.paired(group, region, reference, candidate, rng_seed=557)
                rows.append(dict(folder=folder, kind=kind, noise=noise, region=region,
                                 contrast=contrast, reference=reference, candidate=candidate,
                                 **scores))
    return pd.DataFrame(rows)


def width_choices(confirm):
    """Select between the two layouts by validation loss within each treatment."""
    candidates = confirm[confirm.treatment!='dense']
    return w.choose(candidates, group='treatment')


if __name__ == '__main__':
    selected = pd.concat([load_sweep(f).assign(folder=f) for f in FITS], ignore_index=True)
    selected.to_csv(HERE/'selected.csv', index=False)
    comparisons(selected).to_csv(HERE/'paired.csv', index=False)
