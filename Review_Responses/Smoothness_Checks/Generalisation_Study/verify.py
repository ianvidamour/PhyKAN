"""Independent CPU checks of geometry, training predictions and paired run coverage."""
import numpy as np
import pandas as pd
import torch
from study import HERE, SEEDS, design, target, STEPS, PRIMARY


def check():
    torch.set_num_threads(1)
    for split, folder in [('quadrant','primary'),('edge','edge'),('gap','gap')]:
        clean, noise = {}, {}
        for seed in SEEDS:
            sets = design(seed, split, 256, 5)
            for label in ('train','iid','validation'):
                x = sets[label]
                if split == 'quadrant':
                    assert (x[:,:2]<.5).any(1).all()
                    assert (sets['missing'][:,:2]>=.5).all()
                elif split == 'gap':
                    assert ((x[:,0]<.4)|(x[:,0]>=.6)).all()
                    assert ((sets['gap'][:,0]>=.4)&(sets['gap'][:,0]<.6)).all()
                else:
                    assert ((x[:,0]>=.1)&(x[:,0]<.9)).all()
                    assert (sets['left'][:,0]<.1).all() and (sets['right'][:,0]>=.9).all()
                    assert torch.equal(sets['left'][:,1:],sets['right'][:,1:])
            clean[seed] = target(sets['train'],seed,4,'add').numpy()
            noise[seed] = torch.randn(256,generator=torch.Generator().manual_seed(50000+seed)).numpy()
        checks = [folder] + (['structured','regularised'] if folder=='primary' else [])
        for location in checks:
            for file in (HERE/location).glob('*.csv'):
                df = pd.read_csv(file)
                assert (df.parameters==210).all()
                assert set(df.seed)==set(SEEDS) and set(df.init)=={0,1,2}
                assert set(df.steps)==set(STEPS) and set(df.noise)=={0.,.2}
                predictions = np.load(file.with_suffix('.npy')).reshape(len(df),256)
                diff = predictions - np.stack([clean[k] for k in df.seed])
                np.testing.assert_allclose((diff**2).mean(1),df.train,rtol=1e-5,atol=1e-8)
                delta = np.stack([noise[k] for k in df.seed])*df.noise.values[:,None]
                np.testing.assert_allclose(((diff-delta)**2).mean(1),df.label,rtol=1e-5,atol=1e-8)
        print('Verified',split)
    print('Fits',sum(len(pd.read_csv(f))//len(STEPS) for f in HERE.glob('*/*.csv')))


if __name__ == '__main__':
    check()
