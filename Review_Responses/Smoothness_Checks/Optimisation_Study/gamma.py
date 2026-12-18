"""Test relaxed slope constraints with matched Fourier targets."""
from itertools import product
import pandas as pd
import torch

from banks import HERE, GAMMAS, Banks, Batch
from Normalisation_Study.interaction import samples
from Normalisation_Study.run import STEPS

SEEDS = range(600,612)
KINDS = ('add', '0.1:0', '0.25:0')



def run(width, data, gammas=GAMMAS, prefix='gamma'):
    jobs = list(product(SEEDS, KINDS, (0.,.2), gammas))
    models = [Banks([5,width,1], (5,10), 70000+10*s, g) for s,k,n,g in jobs]
    batch = Batch(models, .01)
    idx = torch.arange(len(SEEDS)*len(KINDS),device='cuda').repeat_interleave(2*len(gammas))
    noise = torch.tensor([j[2] for j in jobs], device='cuda')[:,None]
    x, y, eps = [t[idx] for t in data['train']]
    labels = (y+noise*eps).unsqueeze(-1)
    records = []
    for stop in batch.train(x, labels, STEPS):
        with torch.no_grad():
            pred, stats, outside = batch.predict(x)
            scores = dict(train=(pred-labels).square().mean((1,2)), outside=outside[:,0],
                          saturation=batch.saturation())
            for region in ('validation','iid','missing'):
                tensors = data[region]
                err = batch.predict(tensors[0][idx],stats)[0].squeeze(-1)-tensors[1][idx]
                if region == 'validation':
                    err -= noise*tensors[2][idx]
                scores[region] = err.square().mean(1)
            df = pd.DataFrame(jobs, columns=['seed','kind','noise','gamma'])
            for key, val in scores.items():
                assert torch.isfinite(val).all()
                df[key] = val.cpu().numpy()
            records.append(df.assign(width=width, steps=stop))
            print(width,stop,flush=True)
    pd.concat(records).to_csv(HERE/f'{prefix}_{width}.csv',index=False)


if __name__ == '__main__':
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        data = samples(SEEDS, KINDS, 5, 256)
        for width in (2,4):
            run(width,data)
