"""Paired generalisation experiments. One independent network per batch entry."""
from pathlib import Path
from itertools import product
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.func import functional_call, stack_module_state, vmap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from Fourier_ND_adam_30k_sweep import build_model
from Fourier_1D_KAN_test import make_edge
from Fourier_ND import fourier_smoothness_test

PRIMARY = ('10/20', 'sigmoid', 'silu', 'relu')
STEPS = (500, 1000, 2000, 4000, 6000, 8000)
SEEDS = range(100, 120)


def design(seed, split, size, dim):
    def draw(offset, n):
        return torch.quasirandom.SobolEngine(dim, scramble=True, seed=10000*offset+seed).draw(n)

    def support(offset, n):
        x = draw(offset, 2*n)
        if split == 'quadrant':
            x = x[(x[:, :2] < .5).any(1)]
        elif split == 'edge':
            x[:, 0] = .1 + .8*x[:, 0]
        elif split == 'gap':
            x = x[(x[:, 0] < .4) | (x[:, 0] >= .6)]
        else:
            raise ValueError(split)
        return x[:n]

    points = dict(train=support(1, size), validation=support(2, 512), iid=support(3, 1024))
    base = draw(4, 1024)
    if split == 'quadrant':
        base[:, :2] = .5 + .5*base[:, :2]
        points['missing'] = base
    elif split == 'gap':
        base[:, 0] = .4 + .2*base[:, 0]
        points['gap'] = base
    else:
        for side in ('left', 'right'):
            x = base.clone()
            x[:, 0] = .1*base[:, 0] if side == 'left' else 1-.1*base[:, 0]
            points[side] = x
    combined = torch.cat(list(points.values()))
    assert combined.unique(dim=0).shape == combined.shape
    return points


def target(x, seed, alpha, kind):
    dim = x.shape[1]
    if kind in ('exp', 'coupled'):
        # Exact uniform-cube moments of exp(-a X).
        moment = lambda a: -np.expm1(-a)/a
        if kind == 'exp':
            return ((torch.exp(-3*x)-moment(3)).sum(1) /
                    np.sqrt(dim*(moment(6)-moment(3)**2)))
        mean = moment(3/dim)**dim
        return (torch.exp(-3*x.mean(1))-mean)/np.sqrt(moment(6/dim)**dim-mean**2)
    a = fourier_smoothness_test(x.numpy().T, 100, alpha, seed=seed)
    if kind != 'add':
        rho, first = kind.split(':')
        rho, first = float(rho), int(first)
        phase = np.random.default_rng(seed).uniform(0, 2*np.pi, (dim, 100))
        k = np.arange(1., 101.)
        amp = k**(-alpha)
        def component(i):
            return np.cos(x[:, i:i+1].numpy()*(2*np.pi*k)+phase[i]) @ amp / np.sqrt(amp@amp/2)
        a = np.sqrt(1-rho)*a + np.sqrt(rho)*component(first)*component(first+1)
    return torch.tensor(a, dtype=torch.float32)


def dataset(seeds, split, size, dim, alpha, kind):
    data = []
    for seed in seeds:
        points = design(seed, split, size, dim)
        values = target(torch.cat(list(points.values())), seed, alpha, kind)
        rows = {}
        for name, y in zip(points, values.split([len(p) for p in points.values()])):
            rows[name] = (points[name], y)
            if name in ('train', 'validation'):
                rng = torch.Generator().manual_seed((50000 if name == 'train' else 60000)+seed)
                rows[name] += (torch.randn(y.shape, generator=rng),)
        data.append(rows)
    return {key: tuple(torch.stack(t).cuda() for t in zip(*(r[key] for r in data))) for key in data[0]}


class AdditiveMLP(nn.Module):
    """Separate width-14 sigmoid subnetwork per coordinate, with summed outputs."""
    def __init__(self, dim):
        super().__init__()
        self.layers = nn.ModuleList(nn.Sequential(nn.Linear(1,14), nn.Sigmoid(),
                                                nn.Linear(14,1,bias=False)) for _ in range(dim))

    def forward(self, x):
        return sum(layer(x[:, i:i+1]) for i, layer in enumerate(self.layers))


def network(name, seed, dim):
    if name == 'additive':
        torch.manual_seed(seed)
        return AdditiveMLP(dim)
    if '/' not in name and not name.isdigit():
        activation, *widths = name.split('-')
        return build_model(dim, activation, tuple(map(int, widths)) or (30,), (), seed)
    widths, _, filters = name.rpartition(':')
    filters = tuple(map(int, filters.split('/')))
    model = make_edge(filters, seed, np.load(HERE.parent/'LowFilterVals.npy'),
                      np.load(HERE.parent/'HighFilterVals.npy'), .01,
                      layers=len(filters), dimensions=dim)
    if widths:
        from PhyKAN_Util_v2 import PhyKAN_v2
        torch.manual_seed(seed)
        model = PhyKAN_v2([dim, *map(int, widths.split(',')), 1], filters,
                          model.low_pass_lookup.numpy(), model.high_pass_lookup.numpy(),
                          lr=.01, encode_alpha=3.65, encode_beta=1.9, normalised_input=True)
    return model


def diagnostics(params, model, inputs, scores):
    """Layer-wise gradient RMS on the last update and saturation after it."""
    for i, (key, p) in enumerate(params.items()):
        scaled = torch.sigmoid(p/model.sigmoid_s)
        scores[f'saturated_{i}'] = ((scaled < .01) | (scaled > .99)).float().flatten(1).mean(1)
        scores[f'gain_grad_{i}'] = p.grad[...,0].flatten(1).square().mean(1).sqrt()
        scores[f'cutoff_grad_{i}'] = p.grad[...,1:].flatten(1).square().mean(1).sqrt()
        if i == 0:
            # Compute the individual filter responses before summation on each input edge.
            freq = 10**(model.encode_alpha + model.encode_beta*inputs[...,None,None])
            freq = (4e6/np.pi)*torch.atan(np.pi*freq/4e6)
            low, high = (10**(model.filter_alpha + model.filter_beta*scaled[...,j]) for j in (1,2))
            ratio = freq/high[:,None]
            response = ratio / torch.sqrt(1+ratio.square()) / torch.sqrt(1+(freq/low[:,None]).square())
            centred = response - response.mean(1,keepdim=True)
            normal = nn.functional.normalize(centred, dim=1).permute(0,2,3,4,1)
            corr = normal @ normal.transpose(-1,-2)
            mask = torch.ones_like(corr[0,0,0],dtype=torch.bool).triu(1)
            scores['similar_filters'] = (corr[...,mask].abs()>.99).float().flatten(1).mean(1)
            hidden = (response*(2*scaled[:,None,...,0]-1)).sum((2,4))
            activation = torch.sigmoid(hidden/model.sigmoid_s)
            scores['hidden_extreme'] = ((activation < .01)|(activation > .99)).float().flatten(1).mean(1)


def fit(data, jobs, name, dim, decay=0., late=False, diagnose=False):
    start = time.monotonic()
    models = [network(name, 70000+10*seed+init, dim) for seed, init, noise in jobs]
    model = models[0]
    kan = hasattr(model, 'filter_params')
    count = sum(p.numel() for p in model.parameters())
    params, buffers = stack_module_state(models)
    params = {k: v.detach().cuda().requires_grad_() for k, v in params.items()}
    buffers = {k: v.cuda() for k, v in buffers.items()}
    def forward(p, b, x):
        out = functional_call(model, (p, b), x)
        return (out[-1] if kan else out).squeeze(-1)
    predict = vmap(forward)
    index = torch.tensor([i for i, (s, _, _) in enumerate(jobs) if i == 0 or s != jobs[i-1][0]])
    idx = torch.searchsorted(index, torch.arange(len(jobs)), right=True).cuda()-1
    noise = torch.tensor([j[2] for j in jobs], device='cuda')[:, None]
    x, y, eps = [v[idx] for v in data['train']]
    labels = y + noise*eps
    lr = torch.tensor(.01, device='cuda')
    opt = torch.optim.Adam(params.values(), lr=lr, weight_decay=decay, fused=True, capturable=True)
    def step():
        opt.zero_grad(set_to_none=True)
        # Sum individual mean losses so each model sees its usual gradient.
        (predict(params, buffers, x)-labels).square().mean(1).sum().backward()
        opt.step()

    # Verify the first batch member against ordinary single-network training.
    ref = model.cuda()
    single = torch.optim.Adam(ref.parameters(), lr=.01, weight_decay=decay, fused=True)
    for _ in range(3):
        single.zero_grad()
        out = ref(x[0])
        ((out[-1] if kan else out).flatten()-labels[0]).square().mean().backward()
        single.step()
        step()
    for key, p in ref.named_parameters():
        torch.testing.assert_close(params[key][0], p, atol=2e-4, rtol=2e-4)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    records, predictions = [], []
    previous = 3
    for stop in STEPS:
        if late and previous == 4000:
            lr.fill_(.001)
        for _ in range(stop-previous):
            graph.replay()
        previous = stop
        with torch.no_grad():
            scores = {}
            if diagnose and kan:
                diagnostics(params, model, x, scores)
            for region, tensors in data.items():
                inputs, truth = tensors[:2]
                pred = predict(params, buffers, inputs[idx])
                if region == 'train':
                    scores['label'] = (pred-labels).square().mean(1)
                    predictions.append(pred.cpu().numpy())
                if region == 'validation':
                    scores[region] = (pred-truth[idx]-noise*tensors[2][idx]).square().mean(1)
                else:
                    error = (pred-truth[idx]).square()
                    scores[region] = error.mean(1)
                    if region in ('left','right'):
                        distance = (inputs[..., 0]-.5).abs()-.4
                        for band in range(4):
                            mask = ((distance*40).long().clamp(0, 3) == band)[idx]
                            scores[region+str(band)] = (error*mask).sum(1)/mask.sum(1)
            frame = pd.DataFrame(torch.stack(list(scores.values()), 1).cpu().numpy(), columns=scores)
            assert np.isfinite(frame.values).all()
            frame[['seed','init','noise']] = np.array(jobs)
            frame['model'], frame['parameters'], frame['steps'] = name, count, stop
            frame['seconds_per_fit'] = (time.monotonic()-start)/len(jobs)
            records.append(frame)
    assert int(next(iter(opt.state.values()))['step'].item()) == STEPS[-1]
    return pd.concat(records), np.stack(predictions)


def study(folder, split='quadrant', seeds=SEEDS, inits=3, levels=(0., .2), names=PRIMARY,
          size=256, dim=5, alpha=4, kind='add', decay=0., late=False, diagnose=False):
    path = HERE/folder
    path.mkdir(exist_ok=True)
    jobs = list(product(seeds, range(inits), levels))
    data = dataset(seeds, split, size, dim, alpha, kind)
    for name in names:
        dest = path/(name.replace(':', '-').replace('/', '_')+'.csv')
        if dest.exists():
            continue
        frame, pred = fit(data, jobs, name, dim, decay, late, diagnose)
        np.save(dest.with_suffix('.npy'), pred)
        frame.to_csv(dest.with_suffix('.tmp'), index=False)
        dest.with_suffix('.tmp').replace(dest)
        print(folder, name, len(jobs), round(frame.seconds_per_fit.max()*len(jobs), 1), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        study('primary')
        study('edge', 'edge')
        study('gap', 'gap')
